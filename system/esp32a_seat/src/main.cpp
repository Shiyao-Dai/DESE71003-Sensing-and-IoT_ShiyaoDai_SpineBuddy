// Spine Buddy seat module for ESP32-A.
// Reads two FSR402 modules and publishes them over MQTT.
// Seat AO -> GPIO34. Backrest AO -> GPIO35. Power is 3.3 V.
// Use AO. Do not use DO. Do not use GPIO12.
// Wi-Fi and broker settings live only in the gitignored include/secrets.h. Do not print them.
// sb/seat at 10 Hz, sb/health every 10 s, retained sb/status/esp32a online / offline (last will).
// USB serial carries one CSV line per sample: millis,seat_raw,back_raw,seat_on,back_on.

#include <Arduino.h>
#include <PubSubClient.h>
#include <WiFi.h>
#include <sys/time.h>

#include "secrets.h"

constexpr int PIN_SEAT = 34;
constexpr int PIN_BACK = 35;
constexpr int SAMPLES = 8;
constexpr unsigned long PERIOD_MS = 100;
constexpr unsigned long HEALTH_MS = 10000;
constexpr int THRESHOLD_ON = 800;
constexpr int THRESHOLD_OFF = 500;

constexpr unsigned long BACKOFF_MAX_MS = 30000;
WiFiClient wifiClient;
PubSubClient mqtt(wifiClient);

bool seatOn = false;
bool backOn = false;
bool timeReady = false;

uint32_t wifiReconnects = 0;
uint32_t mqttReconnects = 0;
unsigned long wifiBackoffMs = 1000;
unsigned long mqttBackoffMs = 1000;
unsigned long nextWifiTry = 0;
unsigned long nextMqttTry = 0;
unsigned long nextSample = 0;
unsigned long nextHealth = 0;

int averagePin(int pin) {
  uint32_t sum = 0;
  for (int i = 0; i < SAMPLES; i++) {
    sum += analogRead(pin);
  }
  return static_cast<int>(sum / SAMPLES);
}

bool applyHysteresis(bool currentlyOn, int raw) {
  if (!currentlyOn && raw > THRESHOLD_ON) {
    return true;
  }
  if (currentlyOn && raw < THRESHOLD_OFF) {
    return false;
  }
  return currentlyOn;
}

bool secretsReady() {
  return WIFI_SSID[0] != '\0' && WIFI_PASS[0] != '\0' && MQTT_HOST[0] != '\0' &&
         MQTT_USER[0] != '\0' && MQTT_PASS[0] != '\0';
}

uint64_t utcMillis() {
  timeval now;
  if (gettimeofday(&now, nullptr) != 0) {
    return 0;
  }
  return static_cast<uint64_t>(now.tv_sec) * 1000ULL +
         static_cast<uint64_t>(now.tv_usec) / 1000ULL;
}

bool clockSynced() {
  time_t seconds = time(nullptr);
  return seconds > 1700000000;
}

void syncClock() {
  configTime(0, 0, "pool.ntp.org", "time.nist.gov");
  Serial.println("ntp: waiting");
  unsigned long start = millis();
  while (!clockSynced() && millis() - start < 10000) {
    delay(200);
  }
  timeReady = clockSynced();
  Serial.println(timeReady ? "ntp: ok" : "ntp: not synced yet");
}

unsigned long nextBackoff(unsigned long current) {
  unsigned long doubled = current * 2;
  if (doubled < current || doubled > BACKOFF_MAX_MS) {
    return BACKOFF_MAX_MS;
  }
  return doubled;
}

bool connectWifi() {
  if (WiFi.status() == WL_CONNECTED) {
    return true;
  }
  unsigned long now = millis();
  if (now < nextWifiTry) {
    return false;
  }
  wifiReconnects++;
  Serial.printf("wifi: connecting try %lu\n", wifiReconnects);
  WiFi.disconnect(false, false);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  unsigned long start = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - start < 8000) {
    delay(200);
  }
  if (WiFi.status() == WL_CONNECTED) {
    wifiBackoffMs = 1000;
    Serial.printf("wifi: connected, rssi %d\n", WiFi.RSSI());
    if (!timeReady) {
      syncClock();
    }
    return true;
  }
  Serial.println("wifi: failed");
  nextWifiTry = millis() + wifiBackoffMs;
  wifiBackoffMs = nextBackoff(wifiBackoffMs);
  return false;
}

bool connectMqtt() {
  if (WiFi.status() != WL_CONNECTED) {
    return false;
  }
  if (mqtt.connected()) {
    return true;
  }
  unsigned long now = millis();
  if (now < nextMqttTry) {
    return false;
  }
  mqttReconnects++;
  Serial.printf("mqtt: connecting try %lu\n", mqttReconnects);
  bool ok = mqtt.connect(
      "esp32a",
      MQTT_USER,
      MQTT_PASS,
      "sb/status/esp32a",
      1,
      true,
      "{\"status\":\"offline\",\"device\":\"esp32a\"}");
  if (ok) {
    mqttBackoffMs = 1000;
    mqtt.publish("sb/status/esp32a", "{\"status\":\"online\",\"device\":\"esp32a\"}", true);
    Serial.println("mqtt: connected");
    return true;
  }
  Serial.printf("mqtt: failed state %d\n", mqtt.state());
  nextMqttTry = millis() + mqttBackoffMs;
  mqttBackoffMs = nextBackoff(mqttBackoffMs);
  return false;
}

void publishSeat(int seatRaw, int backRaw) {
  if (!mqtt.connected() || !timeReady) {
    return;
  }
  char body[192];
  snprintf(
      body,
      sizeof(body),
      "{\"ts_ms\":%llu,\"device\":\"esp32a\",\"seat_raw\":%d,\"back_raw\":%d,\"seat_on\":%d,\"back_on\":%d}",
      utcMillis(),
      seatRaw,
      backRaw,
      seatOn ? 1 : 0,
      backOn ? 1 : 0);
  mqtt.publish("sb/seat", body, false);
}

void publishHealth() {
  if (!mqtt.connected() || !timeReady) {
    return;
  }
  char body[192];
  snprintf(
      body,
      sizeof(body),
      "{\"ts_ms\":%llu,\"device\":\"esp32a\",\"rssi\":%d,\"uptime_s\":%lu,\"wifi_reconnects\":%lu,\"mqtt_reconnects\":%lu}",
      utcMillis(),
      WiFi.RSSI(),
      millis() / 1000UL,
      wifiReconnects,
      mqttReconnects);
  mqtt.publish("sb/health", body, false);
}

void setup() {
  Serial.begin(115200);
  delay(200);
  analogReadResolution(12);
  analogSetAttenuation(ADC_11db);

  if (!secretsReady()) {
    Serial.println("secrets: fill include/secrets.h then flash again");
    return;
  }

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.setAutoReconnect(true);
  mqtt.setServer(MQTT_HOST, MQTT_PORT);
  mqtt.setBufferSize(512);
  mqtt.setKeepAlive(30);

  connectWifi();
  if (WiFi.status() == WL_CONNECTED) {
    connectMqtt();
  }
  nextSample = millis();
  nextHealth = millis();
}

void loop() {
  if (!secretsReady()) {
    delay(1000);
    return;
  }

  connectWifi();
  if (WiFi.status() == WL_CONNECTED) {
    connectMqtt();
  }
  mqtt.loop();

  unsigned long now = millis();
  if (now - nextSample >= PERIOD_MS) {
    nextSample = now;
    int seatRaw = averagePin(PIN_SEAT);
    int backRaw = averagePin(PIN_BACK);
    seatOn = applyHysteresis(seatOn, seatRaw);
    backOn = applyHysteresis(backOn, backRaw);
    Serial.printf("%lu,%d,%d,%d,%d\n", millis(), seatRaw, backRaw, seatOn ? 1 : 0, backOn ? 1 : 0);
    publishSeat(seatRaw, backRaw);
  }
  if (now - nextHealth >= HEALTH_MS) {
    nextHealth = now;
    publishHealth();
  }
}
