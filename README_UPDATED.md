# CSI_Carrier v4.0 — complete 3-node ESP32-C6 carrier project

## Files
- `CSI_Carrier.kicad_pro` — KiCad project
- `CSI_Carrier.kicad_sch` — schematic
- `CSI_Carrier.kicad_pcb` — two-layer carrier PCB
- `CSI_Carrier.pretty/` — local footprints
- `fp-lib-table` — project footprint library table
- `BOM.csv` — carrier PCB assembly BOM
- `System_BOM.csv` — complete system BOM

## Board roles and signal flow
1. **U1 — ESP32-C6 #1, Wi-Fi receiver + IMU hub.** U1 receives Wi-Fi packets and must run the ESP-IDF CSI RX callback. The MPU6050 is on U1's I2C bus.
2. **U2 — ESP32-C6 #2, CSI stream capture/processing + DSP.** U2 receives U1's CSI stream over UART1, then can filter, frame and forward features/windows.
3. **U3 — ESP32-C6 #3, CNN-LSTM inference.** U3 receives U2's data over UART2. The on-device CNN-LSTM model still needs to be ported, quantized if necessary, and tested on the C6; this PCB does not prove that model deployment is feasible.

The router is wireless only; there is no physical router connector or RF cable on the carrier. CSI is generated at the receiving Wi-Fi node (U1) because CSI is obtained from received Wi-Fi packets. U2 is the second-stage CSI stream processing node, matching the intended 3-node arrangement.

## Exact wired connections

### UART1 — U1 ↔ U2
- U1 GPIO2 (J1 header pin 12) TX → U2 GPIO3 (J1 header pin 13) RX: `UART_U1_TX_U2_RX`
- U2 GPIO2 (J1 header pin 12) TX → U1 GPIO3 (J1 header pin 13) RX: `UART_U2_TX_U1_RX`
- 3.3 V TTL, crossed TX/RX, common GND.

### UART2 — U2 ↔ U3
- U2 GPIO0 (J1 header pin 7) TX → U3 GPIO1 (J1 header pin 8) RX: `UART_U2_TX_U3_RX`
- U3 GPIO0 (J1 header pin 7) TX → U2 GPIO1 (J1 header pin 8) RX: `UART_U3_TX_U2_RX`
- 3.3 V TTL, crossed TX/RX, common GND.

### MPU6050 — U1
- J4.1 VCC → carrier +3V3 plane (sourced from U2 DevKit 3V3 pin)
- J4.2 GND → common GND
- J4.3 SCL → U1 GPIO7 (U1 J1 header pin 6)
- J4.4 SDA → U1 GPIO6 (U1 J1 header pin 5)
- J4.7 AD0 → GND (I2C address 0x68)
- J4.8 INT → NC in this revision
- J4.5 XDA and J4.6 XCL are NC.

### Status / pause controls — U2
- GPIO10 (U2 J1 header pin 10) → R3 1kΩ → D1 LED → GND (sensing/status indicator).
- GPIO11 (U2 J1 header pin 11) → BTN node; R4 10kΩ pull-up to +3V3; SW1 shorts BTN to GND when pressed.
- GPIO4 is left NC because it is an ESP32-C6 strapping pin; pause button has been moved to GPIO11.

## Power architecture
- Each DevKit is powered and programmed through its own USB-C port/cable.
- The carrier carries a **common GND** plane and UART signals between all three nodes.
- The DevKit 5V and 3V3 rails are **not tied between boards**. The U2 3V3 output feeds the carrier +3V3 plane for the MPU6050, pull-ups, bypass capacitors and button pull-up. U2 5V is only brought to TP1 as a measurement point.
- Power all three DevKits during operation. Do not connect an external 5V supply to the carrier or tie any DevKit 3V3 outputs together. Avoid powering only part of the chain while leaving its UART/I2C partners unpowered.
- R1/R2 4.7kΩ pull-ups should be populated only if the GY-521 breakout does not already contain suitable pull-ups. Check the actual module before assembly.

## Mechanical footprint correction
- The 1x16 socket rows are placed at **22.22 mm centre-to-centre** for the Espressif ESP32-C6-DevKitC-1 v1.2 mechanical drawing; pin pitch is 2.54 mm.
- Confirm your physical DevKit revision before fabrication. If your exact board revision differs, measure it and adjust the socket positions before ordering.
- Top and bottom copper antenna keep-outs are present for all three DevKit positions. Keep metal, copper and mounting hardware out of those regions.
- The left U1 area has narrow tabs/neck geometry; do not cut the tabs unless the PCB routing/panelization is redesigned. UART1 tracks cross this area.

## KiCad validation required before fabrication
1. Open `CSI_Carrier.kicad_pro` in KiCad 10 (the source project uses KiCad 10 file format).
2. Press **B** in PCB Editor to refill the GND and +3V3 copper zones. Confirm the +3V3 top zone connects J1.1 and all 3V3 component pads; confirm GND pour connects all ground pads.
3. Run **Inspect → Electrical Rules Checker** on the schematic and **Inspect → Design Rules Checker** on the PCB.
4. Confirm the physical ESP32-C6-DevKitC-1 revision, header row spacing, socket insertion depth, board edge/USB clearance, and mounting holes.
5. Inspect all Gerbers and the drill file. Do not fabricate until KiCad reports no unconnected items and all intended clearances are accepted.

## Scope / limitations
- This project defines the carrier's electrical connections and mechanical socket layout. Firmware configuration, UART baud rates/protocol, CSI callback and model conversion are separate software tasks.
- UART pin routing uses the ESP32-C6 GPIO matrix; configure the UART peripherals in firmware for the exact GPIO0/1 and GPIO2/3 assignments shown above.
- This environment did not have KiCad installed, so **no KiCad ERC/DRC run or fabrication certification is claimed**. The project includes the intended copper zones/tracks; refill and run KiCad's checks locally.

## References
- Espressif ESP32-C6-DevKitC-1 user guide and v1.2 pinout/mechanical drawing: https://docs.espressif.com/projects/esp-dev-kits/en/latest/esp32c6/esp32-c6-devkitc-1/user_guide.html
- ESP-IDF ESP32-C6 Wi-Fi CSI API: https://docs.espressif.com/projects/esp-idf/en/release-v6.0/esp32c6/api-guides/wifi-driver/wifi-vendor-features.html
