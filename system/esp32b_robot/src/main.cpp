// Spine Buddy ESP32-B desk robot. USB serial works with no secrets file.
// Servos: lower GPIO25 (body), upper GPIO26 (head). 180 is upright, smaller angles lean forward.
// External 5 V for the servos, common ground with the ESP32.
// OLED SSD1315 at 0x3C, SDA GPIO21, SCL GPIO22, VCC 3.3 V.
// Wi-Fi and broker settings live only in the gitignored include/secrets.h. Do not print them.
//
// Commands on sb/robot/state (JSON {"state": ..., "t_ms": ...}) or USB serial:
//   upright  both 180, smile                       (serial: idle, face=smile)
//   nod      head 180 <-> 120, neutral face         (serial: a1, face=neutral)  SLOUCH_ALERT
//   slouch   both 120 (bent), sad face              (serial: a2, face=sad)      SIT_TOO_LONG
//   shake    bent, head 100 <-> 140, sad face       (serial: a3, shake)         SEVERE
// sb/robot/angle {"id": "a"|"b", "angle": deg, "speed": deg/s} or serial a=<deg>, b=<deg>
// moves one servo by hand until the next state command.
// sb/robot/status echoes the pose, angles, speed and the last command t_ms at 5 Hz.
#include <Arduino.h>
#include <ESP32Servo.h>
#include <PubSubClient.h>
#include <U8g2lib.h>
#include <WiFi.h>
#include <Wire.h>

#if __has_include("secrets.h")
#include "secrets.h"
#define HAS_SECRETS 1
#else
#define HAS_SECRETS 0
#define WIFI_SSID ""
#define WIFI_PASS ""
#define MQTT_HOST ""
#define MQTT_PORT 1883
#define MQTT_USER ""
#define MQTT_PASS ""
#endif

const int PIN_LOWER = 25;
const int PIN_UPPER = 26;
const int PIN_OLED_SDA = 21;
const int PIN_OLED_SCL = 22;

const int POSE_UPRIGHT = 180;
const int POSE_BEND = 120;
const int NOD_HIGH = 180;
const int NOD_LOW = 120;
const int SHAKE_LOW = 100;
const int SHAKE_HIGH = 140;
const float SPEED_DPS = 50.0f;
const unsigned long STATUS_MS = 200;
const unsigned long BACKOFF_MAX_MS = 30000;
const int STAGGER_MS = 40;

enum Mode { MODE_UPRIGHT, MODE_SLOUCH_ALERT, MODE_SIT_TOO_LONG, MODE_SEVERE };

Servo lowerServo;
Servo upperServo;
WiFiClient wifiClient;
PubSubClient mqtt(wifiClient);
U8G2_SSD1315_128X64_NONAME_F_HW_I2C oled(U8G2_R0, U8X8_PIN_NONE, PIN_OLED_SCL, PIN_OLED_SDA);

Mode mode = MODE_UPRIGHT;
bool manual = false;
float moveSpeed = SPEED_DPS;
float lowerNow = POSE_UPRIGHT;
float upperNow = POSE_UPRIGHT;
float lowerTarget = POSE_UPRIGHT;
float upperTarget = POSE_UPRIGHT;
int swingDir = -1;
int lastLowerSent = -1;
int lastUpperSent = -1;
long lastCommandMs = 0;
unsigned long lastStatusMs = 0;
unsigned long lastServiceMs = 0;
bool wifiBeginPending = false;
unsigned long nextWifiTry = 0;
unsigned long nextMqttTry = 0;
unsigned long wifiBackoffMs = 1000;
unsigned long mqttBackoffMs = 1000;
char line[64];
int lineLength = 0;

const char *modeName(Mode value) {
  switch (value) {
    case MODE_SLOUCH_ALERT:
      return "SLOUCH_ALERT";
    case MODE_SIT_TOO_LONG:
      return "SIT_TOO_LONG";
    case MODE_SEVERE:
      return "SEVERE";
    default:
      return "UPRIGHT";
  }
}

const char *poseName(Mode value) {
  switch (value) {
    case MODE_SLOUCH_ALERT:
      return "nod";
    case MODE_SIT_TOO_LONG:
      return "slouch";
    case MODE_SEVERE:
      return "shake";
    default:
      return "upright";
  }
}

const char *faceName(Mode value) {
  switch (value) {
    case MODE_SLOUCH_ALERT:
      return "neutral";
    case MODE_SIT_TOO_LONG:
    case MODE_SEVERE:
      return "sad";
    default:
      return "smile";
  }
}

bool swinging(Mode value) {
  return value == MODE_SLOUCH_ALERT || value == MODE_SEVERE;
}

void drawFace(Mode value) {
  oled.clearBuffer();
  oled.drawDisc(40, 24, 5);
  oled.drawDisc(88, 24, 5);
  if (value == MODE_UPRIGHT) {
    oled.drawCircle(64, 36, 16, U8G2_DRAW_LOWER_LEFT | U8G2_DRAW_LOWER_RIGHT);
  } else if (value == MODE_SLOUCH_ALERT) {
    oled.drawHLine(46, 50, 36);
  } else {
    oled.drawCircle(64, 58, 16, U8G2_DRAW_UPPER_LEFT | U8G2_DRAW_UPPER_RIGHT);
  }
  oled.sendBuffer();
}

void publishStatus() {
  if (!mqtt.connected()) {
    return;
  }
  char body[180];
  snprintf(body, sizeof(body),
           "{\"state\":\"%s\",\"a\":%d,\"b\":%d,\"speed\":%d,\"t_ms\":%ld,\"ack_ms\":%lu}",
           poseName(mode), (int)(lowerNow + 0.5f), (int)(upperNow + 0.5f), (int)(moveSpeed + 0.5f),
           lastCommandMs, millis());
  mqtt.publish("sb/robot/status", body, true);
  lastStatusMs = millis();
}

void setMode(Mode next) {
  manual = false;
  moveSpeed = SPEED_DPS;
  mode = next;
  swingDir = -1;
  switch (mode) {
    case MODE_SLOUCH_ALERT:
      lowerTarget = POSE_UPRIGHT;
      upperTarget = NOD_LOW;
      break;
    case MODE_SIT_TOO_LONG:
      lowerTarget = POSE_BEND;
      upperTarget = POSE_BEND;
      break;
    case MODE_SEVERE:
      lowerTarget = POSE_BEND;
      upperTarget = SHAKE_LOW;
      break;
    default:
      lowerTarget = POSE_UPRIGHT;
      upperTarget = POSE_UPRIGHT;
      break;
  }
  Serial.print("state=");
  Serial.println(modeName(mode));
  Serial.print("face=");
  Serial.println(faceName(mode));
  drawFace(mode);
  publishStatus();
}

bool findInt(const char *text, const char *key, long &value) {
  const char *cursor = strstr(text, key);
  if (cursor == nullptr) {
    return false;
  }
  cursor += strlen(key);
  while (*cursor == ' ' || *cursor == '"' || *cursor == ':') {
    cursor++;
  }
  bool negative = *cursor == '-';
  if (negative) {
    cursor++;
  }
  if (!isdigit(static_cast<unsigned char>(*cursor))) {
    return false;
  }
  long number = 0;
  while (isdigit(static_cast<unsigned char>(*cursor))) {
    number = number * 10 + (*cursor - '0');
    cursor++;
  }
  value = negative ? -number : number;
  return true;
}

int clampAngle(long angle) {
  if (angle < 0) {
    return 0;
  }
  if (angle > 180) {
    return 180;
  }
  return (int)angle;
}

bool parseAngleCommand(const char *text, char name, float &target) {
  if (text[0] != name || text[1] != '=' || text[2] == '\0') {
    return false;
  }
  for (const char *cursor = text + 2; *cursor != '\0'; cursor++) {
    if (!isdigit(static_cast<unsigned char>(*cursor))) {
      return false;
    }
  }
  target = clampAngle(atol(text + 2));
  manual = true;
  return true;
}

void applyAngleMessage(const char *text) {
  long angle = 0;
  long speed = 0;
  if (!findInt(text, "\"angle\"", angle)) {
    return;
  }
  if (findInt(text, "\"speed\"", speed) && speed >= 10 && speed <= 180) {
    moveSpeed = speed;
  }
  manual = true;
  if (strstr(text, "\"id\":\"b\"") != nullptr || strstr(text, "\"id\": \"b\"") != nullptr) {
    upperTarget = clampAngle(angle);
  } else {
    lowerTarget = clampAngle(angle);
  }
  publishStatus();
}

bool matches(const char *text, const char *const *words, int count) {
  for (int i = 0; i < count; i++) {
    if (strcmp(text, words[i]) == 0) {
      return true;
    }
  }
  return false;
}

bool hasQuoted(const char *text, const char *word) {
  char quoted[24];
  snprintf(quoted, sizeof(quoted), "\"%s\"", word);
  return strstr(text, quoted) != nullptr;
}

void applyText(const char *text) {
  static const char *const SEVERE_WORDS[] = {"shake", "a3", "face=shake"};
  static const char *const SIT_WORDS[] = {"slouch", "a2", "face=sad", "face=hunch"};
  static const char *const NOD_WORDS[] = {"nod", "a1", "face=neutral", "face=nod"};
  static const char *const UPRIGHT_WORDS[] = {"upright", "idle", "ok", "face=smile", "face=happy"};
  if (matches(text, SEVERE_WORDS, 3) || hasQuoted(text, "shake")) {
    setMode(MODE_SEVERE);
  } else if (matches(text, SIT_WORDS, 4) || hasQuoted(text, "slouch")) {
    setMode(MODE_SIT_TOO_LONG);
  } else if (matches(text, NOD_WORDS, 4) || hasQuoted(text, "nod")) {
    setMode(MODE_SLOUCH_ALERT);
  } else if (matches(text, UPRIGHT_WORDS, 5) || hasQuoted(text, "upright")) {
    setMode(MODE_UPRIGHT);
  } else if (parseAngleCommand(text, 'a', lowerTarget) || parseAngleCommand(text, 'b', upperTarget)) {
    publishStatus();
  }
}

void onMqtt(char *topic, byte *payload, unsigned int length) {
  char text[160];
  unsigned int count = length < sizeof(text) - 1 ? length : sizeof(text) - 1;
  memcpy(text, payload, count);
  text[count] = '\0';
  long sentMs = 0;
  if (findInt(text, "\"t_ms\"", sentMs)) {
    lastCommandMs = sentMs;
  }
  if (strcmp(topic, "sb/robot/angle") == 0) {
    applyAngleMessage(text);
  } else {
    applyText(text);
  }
}

bool mqttWanted() {
  return HAS_SECRETS && MQTT_HOST[0] != '\0';
}

unsigned long nextBackoff(unsigned long current) {
  unsigned long doubled = current * 2;
  if (doubled < current || doubled > BACKOFF_MAX_MS) {
    return BACKOFF_MAX_MS;
  }
  return doubled;
}

void connectWifi() {
  if (WiFi.status() == WL_CONNECTED) {
    if (wifiBeginPending) {
      wifiBeginPending = false;
      wifiBackoffMs = 1000;
      Serial.println("wifi: connected");
    }
    return;
  }
  if (millis() < nextWifiTry) {
    return;
  }
  if (!wifiBeginPending) {
    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_SSID, WIFI_PASS);
    wifiBeginPending = true;
    nextWifiTry = millis() + 8000;
    Serial.println("wifi: connecting");
    return;
  }
  Serial.println("wifi: failed");
  wifiBeginPending = false;
  WiFi.disconnect(false, false);
  nextWifiTry = millis() + wifiBackoffMs;
  wifiBackoffMs = nextBackoff(wifiBackoffMs);
}

void connectMqtt() {
  if (WiFi.status() != WL_CONNECTED || mqtt.connected() || millis() < nextMqttTry) {
    return;
  }
  bool ok;
  if (MQTT_USER[0] != '\0') {
    ok = mqtt.connect("esp32b", MQTT_USER, MQTT_PASS, "sb/robot/status", 0, false, "{\"state\":\"offline\"}");
  } else {
    ok = mqtt.connect("esp32b", "sb/robot/status", 0, false, "{\"state\":\"offline\"}");
  }
  if (!ok) {
    Serial.println("mqtt: failed");
    nextMqttTry = millis() + mqttBackoffMs;
    mqttBackoffMs = nextBackoff(mqttBackoffMs);
    return;
  }
  mqtt.subscribe("sb/robot/state");
  mqtt.subscribe("sb/robot/angle");
  mqttBackoffMs = 1000;
  Serial.println("mqtt: connected");
  publishStatus();
}

void approach(float &current, float target, float step) {
  float difference = target - current;
  if (difference > step) {
    current += step;
  } else if (difference < -step) {
    current -= step;
  } else {
    current = target;
  }
}

void writeServo(Servo &servo, float current, int &lastSent, char label) {
  int angle = clampAngle((long)(current + 0.5f));
  if (angle == lastSent) {
    return;
  }
  servo.write(angle);
  lastSent = angle;
  Serial.print(label);
  Serial.print("=");
  Serial.println(angle);
}

void service(float step) {
  if (!manual && mode == MODE_SLOUCH_ALERT) {
    lowerTarget = POSE_UPRIGHT;
    upperTarget = swingDir < 0 ? NOD_LOW : NOD_HIGH;
  } else if (!manual && mode == MODE_SEVERE) {
    lowerTarget = POSE_BEND;
    upperTarget = swingDir < 0 ? SHAKE_LOW : SHAKE_HIGH;
  }
  approach(lowerNow, lowerTarget, step);
  approach(upperNow, upperTarget, step);
  if (!manual && swinging(mode) && fabs(upperNow - upperTarget) < 0.5f) {
    swingDir = -swingDir;
  }
  writeServo(lowerServo, lowerNow, lastLowerSent, 'a');
  writeServo(upperServo, upperNow, lastUpperSent, 'b');
}

void readSerial() {
  while (Serial.available() > 0) {
    char next = (char)Serial.read();
    if (next == '\n' || next == '\r') {
      if (lineLength > 0) {
        line[lineLength] = '\0';
        applyText(line);
        lineLength = 0;
      }
    } else if (lineLength < (int)sizeof(line) - 1) {
      line[lineLength++] = next;
    }
  }
}

void setup() {
  Serial.begin(115200);
  delay(200);
  lowerServo.setPeriodHertz(50);
  upperServo.setPeriodHertz(50);
  lowerServo.attach(PIN_LOWER, 500, 2400);
  lowerServo.write(POSE_UPRIGHT);
  lastLowerSent = POSE_UPRIGHT;
  delay(STAGGER_MS);
  upperServo.attach(PIN_UPPER, 500, 2400);
  upperServo.write(POSE_UPRIGHT);
  lastUpperSent = POSE_UPRIGHT;

  Wire.begin(PIN_OLED_SDA, PIN_OLED_SCL);
  oled.setI2CAddress(0x3C << 1);
  oled.begin();
  oled.setPowerSave(0);
  oled.setContrast(32);

  mqtt.setServer(MQTT_HOST, MQTT_PORT);
  mqtt.setCallback(onMqtt);
  setMode(MODE_UPRIGHT);
  lastServiceMs = millis();
  Serial.println("ready. cmd: upright nod slouch shake (idle a1 a2 a3), a=<deg> b=<deg>");
  if (!mqttWanted()) {
    Serial.println("mqtt: off, no secrets.h");
  }
}

void loop() {
  readSerial();
  if (mqttWanted()) {
    connectWifi();
    connectMqtt();
    if (mqtt.connected()) {
      mqtt.loop();
    }
  }

  unsigned long now = millis();
  float elapsed = (now - lastServiceMs) / 1000.0f;
  lastServiceMs = now;
  if (elapsed > 0.05f) {
    elapsed = 0.05f;
  }
  service(moveSpeed * elapsed);
  if (mqtt.connected() && now - lastStatusMs > STATUS_MS) {
    publishStatus();
  }
}
