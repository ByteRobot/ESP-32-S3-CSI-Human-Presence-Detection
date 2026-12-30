/*
 * SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "freertos/event_groups.h"

#include "nvs_flash.h"

#include "esp_mac.h"
#include "rom/ets_sys.h"
#include "esp_log.h"
#include "esp_wifi.h"
#include "esp_netif.h"
#include "esp_now.h"

#include "lwip/inet.h"
#include "lwip/netdb.h"
#include "lwip/sockets.h"
#include "ping/ping_sock.h"

#include "protocol_examples_common.h"
#include "esp_csi_gain_ctrl.h"

#define CONFIG_SEND_FREQUENCY       100
#define CSI_UDP_TARGET_IP           "192.168.0.108"
#define CSI_UDP_TARGET_PORT         5555
#define CSI_UDP_QUEUE_LEN           8
#define CSI_UDP_LINE_MAX            1600
#define CSI_UDP_SEND_EVERY_N        3

#if CONFIG_IDF_TARGET_ESP32C5 || CONFIG_IDF_TARGET_ESP32C61
#define CSI_FORCE_LLTF              0
#endif
#define CONFIG_FORCE_GAIN           0

#if CONFIG_IDF_TARGET_ESP32S3 || CONFIG_IDF_TARGET_ESP32C3 || CONFIG_IDF_TARGET_ESP32C5 || CONFIG_IDF_TARGET_ESP32C6 || CONFIG_IDF_TARGET_ESP32C61
#define CONFIG_GAIN_CONTROL         1
#endif

#if ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(6, 0, 0)
#define ESP_IF_WIFI_STA ESP_MAC_WIFI_STA
#endif

static const char *TAG = "csi_recv_router";

typedef struct {
    char line[CSI_UDP_LINE_MAX];
} csi_udp_msg_t;

static QueueHandle_t s_csi_udp_queue = NULL;

static void csi_udp_sender_task(void *arg)
{
    (void)arg;
    int sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_IP);
    if (sock < 0) {
        ESP_LOGE(TAG, "Failed to create UDP socket (errno=%d)", errno);
        vTaskDelete(NULL);
        return;
    }

    struct sockaddr_in dest_addr = {0};
    dest_addr.sin_family = AF_INET;
    dest_addr.sin_port = htons(CSI_UDP_TARGET_PORT);
    inet_pton(AF_INET, CSI_UDP_TARGET_IP, &dest_addr.sin_addr.s_addr);

    csi_udp_msg_t msg;
    uint32_t tx_ok = 0;
    uint32_t tx_err = 0;

    while (true) {
        if (xQueueReceive(s_csi_udp_queue, &msg, portMAX_DELAY) == pdTRUE) {
            size_t len = strnlen(msg.line, sizeof(msg.line) - 1);
            if (len > 0) {
                int sent = sendto(sock, msg.line, len, 0,
                                  (struct sockaddr *)&dest_addr, sizeof(dest_addr));
                if (sent < 0) {
                    int err = errno;
                    tx_err++;
                    if (tx_err <= 5 || (tx_err % 200) == 0) {
                        ESP_LOGW(TAG, "UDP sendto failed (errno=%d, err_count=%" PRIu32 ")", err, tx_err);
                    }
                    if (err == ENOMEM) {
                        vTaskDelay(pdMS_TO_TICKS(10));
                    }
                } else {
                    tx_ok++;
                    if ((tx_ok % 200) == 0) {
                        ESP_LOGI(TAG, "UDP TX ok (%" PRIu32 " pkts) -> %s:%d",
                                 tx_ok, CSI_UDP_TARGET_IP, CSI_UDP_TARGET_PORT);
                    }
                }
            }
        }
    }
}

static void enqueue_csi_udp_line(const char *line)
{
    if (!s_csi_udp_queue || !line) {
        return;
    }
    csi_udp_msg_t msg;
    snprintf(msg.line, sizeof(msg.line), "%s", line);
    if (xQueueSend(s_csi_udp_queue, &msg, 0) != pdTRUE) {
        static uint32_t s_drop = 0;
        s_drop++;
        if ((s_drop % 200) == 1) {
            ESP_LOGW(TAG, "UDP queue full, dropped=%" PRIu32, s_drop);
        }
    }
}

static void wifi_csi_rx_cb(void *ctx, wifi_csi_info_t *info)
{
    if (!info || !info->buf) {
        ESP_LOGW(TAG, "<%s> wifi_csi_cb", esp_err_to_name(ESP_ERR_INVALID_ARG));
        return;
    }

    if (memcmp(info->mac, ctx, 6)) {
        return;
    }

    const wifi_pkt_rx_ctrl_t *rx_ctrl = &info->rx_ctrl;
    static int s_count = 0;
    float compensate_gain = 1.0f;
    static uint8_t agc_gain = 0;
    static int8_t fft_gain = 0;
#if CONFIG_GAIN_CONTROL
    static uint8_t agc_gain_baseline = 0;
    static int8_t fft_gain_baseline = 0;
    esp_csi_gain_ctrl_get_rx_gain(rx_ctrl, &agc_gain, &fft_gain);
    if (s_count < 100) {
        esp_csi_gain_ctrl_record_rx_gain(agc_gain, fft_gain);
    } else if (s_count == 100) {
        esp_csi_gain_ctrl_get_rx_gain_baseline(&agc_gain_baseline, &fft_gain_baseline);
#if CONFIG_FORCE_GAIN
        esp_csi_gain_ctrl_set_rx_force_gain(agc_gain_baseline, fft_gain_baseline);
        ESP_LOGI(TAG, "fft_force %d, agc_force %d", fft_gain_baseline, agc_gain_baseline);
#endif
    }
    esp_csi_gain_ctrl_get_gain_compensation(&compensate_gain, agc_gain, fft_gain);
#endif

    char line[CSI_UDP_LINE_MAX];
    int pos = 0;

#if CONFIG_IDF_TARGET_ESP32C5 || CONFIG_IDF_TARGET_ESP32C6 || CONFIG_IDF_TARGET_ESP32C61
    pos += snprintf(line + pos, sizeof(line) - pos,
                    "CSI_DATA,%d," MACSTR ",%d,%d,%d,%d,%d,%d,%d,%d,%d",
                    s_count, MAC2STR(info->mac), rx_ctrl->rssi, rx_ctrl->rate,
                    rx_ctrl->noise_floor, fft_gain, agc_gain, rx_ctrl->channel,
                    rx_ctrl->timestamp, rx_ctrl->sig_len, rx_ctrl->cur_bb_format);
#else
    pos += snprintf(line + pos, sizeof(line) - pos,
                    "CSI_DATA,%d," MACSTR ",%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d",
                    s_count, MAC2STR(info->mac), rx_ctrl->rssi, rx_ctrl->rate, rx_ctrl->sig_mode,
                    rx_ctrl->mcs, rx_ctrl->cwb, rx_ctrl->smoothing, rx_ctrl->not_sounding,
                    rx_ctrl->aggregation, rx_ctrl->stbc, rx_ctrl->fec_coding, rx_ctrl->sgi,
                    rx_ctrl->noise_floor, rx_ctrl->ampdu_cnt, rx_ctrl->channel, rx_ctrl->secondary_channel,
                    rx_ctrl->timestamp, rx_ctrl->ant, rx_ctrl->sig_len, rx_ctrl->sig_mode);
#endif

#if (CONFIG_IDF_TARGET_ESP32C5 || CONFIG_IDF_TARGET_ESP32C61) && CSI_FORCE_LLTF
    int16_t csi = ((int16_t)(((((uint16_t)info->buf[1]) << 8) | info->buf[0]) << 4) >> 4);
    pos += snprintf(line + pos, sizeof(line) - pos,
                    ",%d,%d,\"[%d", (info->len - 2) / 2, info->first_word_invalid,
                    (int16_t)(compensate_gain * csi));
    for (int i = 2; i < (info->len - 2) && pos < (int)sizeof(line) - 16; i += 2) {
        csi = ((int16_t)(((((uint16_t)info->buf[i + 1]) << 8) | info->buf[i]) << 4) >> 4);
        pos += snprintf(line + pos, sizeof(line) - pos, ",%d", (int16_t)(compensate_gain * csi));
    }
#else
    pos += snprintf(line + pos, sizeof(line) - pos,
                    ",%d,%d,\"[%d", info->len, info->first_word_invalid,
                    (int16_t)(compensate_gain * info->buf[0]));
    for (int i = 1; i < info->len && pos < (int)sizeof(line) - 16; i++) {
        pos += snprintf(line + pos, sizeof(line) - pos, ",%d", (int16_t)(compensate_gain * info->buf[i]));
    }
#endif
    snprintf(line + pos, sizeof(line) - pos, "]\n");

    ets_printf("%s", line);
    if ((s_count % CSI_UDP_SEND_EVERY_N) == 0) {
        enqueue_csi_udp_line(line);
    }
    s_count++;
}

static void wifi_csi_init(void)
{
#if CONFIG_IDF_TARGET_ESP32C5 || CONFIG_IDF_TARGET_ESP32C61
    wifi_csi_config_t csi_config = {
        .enable                   = true,
        .acquire_csi_legacy       = true,
        .acquire_csi_force_lltf   = CSI_FORCE_LLTF,
        .acquire_csi_ht20         = true,
        .acquire_csi_ht40         = true,
        .acquire_csi_vht          = false,
        .acquire_csi_su           = false,
        .acquire_csi_mu           = false,
        .acquire_csi_dcm          = false,
        .acquire_csi_beamformed   = false,
        .acquire_csi_he_stbc_mode = 2,
        .val_scale_cfg            = 0,
        .dump_ack_en              = false,
        .reserved                 = false
    };
#elif CONFIG_IDF_TARGET_ESP32C6
    wifi_csi_config_t csi_config = {
        .enable                 = true,
        .acquire_csi_legacy     = true,
        .acquire_csi_ht20       = true,
        .acquire_csi_ht40       = true,
        .acquire_csi_su         = false,
        .acquire_csi_mu         = false,
        .acquire_csi_dcm        = false,
        .acquire_csi_beamformed = false,
        .acquire_csi_he_stbc    = 2,
        .val_scale_cfg          = false,
        .dump_ack_en            = false,
        .reserved               = false
    };
#else
    wifi_csi_config_t csi_config = {
        .lltf_en           = true,
        .htltf_en          = false,
        .stbc_htltf2_en    = false,
        .ltf_merge_en      = true,
        .channel_filter_en = true,
        .manu_scale        = true,
        .shift             = true,
    };
#endif
    static wifi_ap_record_t s_ap_info = {0};
    ESP_ERROR_CHECK(esp_wifi_sta_get_ap_info(&s_ap_info));
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi_config));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(wifi_csi_rx_cb, s_ap_info.bssid));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));
}

static esp_err_t wifi_ping_router_start(void)
{
    static esp_ping_handle_t ping_handle = NULL;

    esp_ping_config_t ping_config = ESP_PING_DEFAULT_CONFIG();
    ping_config.count             = 0;
    ping_config.interval_ms       = 1000 / CONFIG_SEND_FREQUENCY;
    ping_config.task_stack_size   = 3072;
    ping_config.data_size         = 1;

    esp_netif_ip_info_t local_ip;
    esp_netif_get_ip_info(esp_netif_get_handle_from_ifkey("WIFI_STA_DEF"), &local_ip);
    ESP_LOGI(TAG, "got ip:" IPSTR ", gw: " IPSTR, IP2STR(&local_ip.ip), IP2STR(&local_ip.gw));
    ping_config.target_addr.u_addr.ip4.addr = ip4_addr_get_u32(&local_ip.gw);
    ping_config.target_addr.type = ESP_IPADDR_TYPE_V4;

    esp_ping_callbacks_t cbs = { 0 };
    esp_ping_new_session(&ping_config, &cbs, &ping_handle);
    esp_ping_start(ping_handle);

    return ESP_OK;
}

void app_main(void)
{
    ESP_ERROR_CHECK(nvs_flash_init());
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());

    ESP_ERROR_CHECK(example_connect());

    s_csi_udp_queue = xQueueCreate(CSI_UDP_QUEUE_LEN, sizeof(csi_udp_msg_t));
    if (s_csi_udp_queue) {
        xTaskCreate(csi_udp_sender_task, "csi_udp_tx", 4096, NULL, 5, NULL);
    }

    wifi_csi_init();
    wifi_ping_router_start();
}
