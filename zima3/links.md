# Ropvacnic S1 links

Label on unit: S1, 7.4 V (2S Li-ion), 12 V input. Listings say 4400 mAh.

## Product
- [Ropvacnic site](https://www.ropvacnic.com/)
- [Gadgeteer S1 deal/specs](https://the-gadgeteer.com/2026/06/29/ropvacnic-s1-robot-vacuum-mop-deal/)
- [manuals.plus S1 (B0FNMG95LW)](https://manuals.plus/asin/B0FNMG95LW)
- [manuals.plus S1 (B0CWLM4FB2)](https://manuals.plus/asin/B0CWLM4FB2)
- [ROPVACNIC iOS app](https://apps.apple.com/us/app/ropvacnic/id6447345112)

## Tuya / local control with the stock board
- [Ropvacnic S1 in Home Assistant via LocalTuya (DP map)](https://dailycmd.blogspot.com/2026/?m=0)
- [LocalTuya with robot vacuums](https://community.home-assistant.io/t/use-localtuya-with-robot-vacuum/442541)
- [Generic Tuya vacuum ESPHome config (Eufy 30C, Ionvac)](https://community.home-assistant.io/t/generic-tuya-smart-vacuum-eufy-ionvac-esphome-config/1010602)
- [Replace Tuya module with ESP-12](https://blakadder.com/replace-tuya-esp12/)
- [Flashing CB3S with ESPHome](https://community.home-assistant.io/t/flashing-tuya-devices-with-esphome-cb3s/861030)
- [tinytuya](https://github.com/jasonacox/tinytuya)
- [OpenBeken](https://github.com/openshwprojects/OpenBK7231T_App)
- [ESPHome Tuya MCU component](https://esphome.io/components/tuya.html)

## Brain transplant references
- [Roomba hacked with Pico W / ESP32-S3](https://circuitdigest.com/news/hacking-roomba-turn-your-vacuum-into-a-web-controlled-robot-with-esp32)
- [Nomadic N150 rebrain with ESP32 + Teensy](https://www.hackster.io/news/clay-mcpherson-rebrains-a-1990s-nomadic-n150-robot-with-an-espressif-esp32-teensy-pairing-b1db5a528d60)
- [Pi + ESP32 two-board vacuum architecture](https://git.alexako.com/alex/koji/commit/52d329812dce5017c8bd8ac8d8b4616c37c71e16)
- [micro-ROS for ESP32](https://github.com/micro-ROS/micro_ros_espidf_component)

## Parts
- [TB6612FNG motor driver datasheet](https://www.sparkfun.com/datasheets/Robotics/TB6612FNG.pdf)
- [TP5100 1S/2S charger module](https://www.google.com/search?q=TP5100+2S+charger+module+datasheet)
- [BNO085 IMU (Adafruit)](https://learn.adafruit.com/adafruit-9-dof-orientation-imu-fusion-breakout-bno085)

## Arm
- [SO-ARM100/101 (STS3215 servos, 7.4 V version)](https://github.com/TheRobotStudio/SO-ARM100)
- [SO-ARM102 (Robonine)](https://github.com/roboninecom/SO-ARM102): SO-101 successor, same joint layout and LeRobot names, parallel gripper, PET-CF frame, 300 g payload, 483 mm reach. Follower runs on 12 V (STS3235/STS3250/STS3215 12 V), so a 2S pack needs a boost converter.
- [AM-ARM200](https://github.com/liyiteng/AM-ARM): 6+1 DoF Feetech arm, LeRobot compatible
- [LeRobotDepot](https://github.com/maximilienroberti/lerobotdepot): catalog of LeRobot-compatible arms, grippers and mobile manipulators
- [LeRobot](https://github.com/huggingface/lerobot)

## Similar mobile manipulators
- [LeKiwi](https://github.com/SIGRobotics-UIUC/LeKiwi): SO-101 on a 3-wheel omni base, supported in LeRobot
- [XLeRobot](https://github.com/Vector-Wangel/XLeRobot): dual SO-101 mobile home robot, about $660
