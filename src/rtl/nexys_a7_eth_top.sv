// ============================================================================
// File: nexys_a7_eth_top.sv
// Target Board: Digilent Nexys A7-100T (Artix-7 XC7A100T-1CSG324C)
// PHY: Microchip / SMSC LAN8720A RMII Ethernet PHY
// Description: Top-level SystemVerilog wrapper for Nexys A7 Ethernet Ingestion.
//              Synthesizes 50 MHz RMII reference clock and 100 MHz system clock,
//              drives LAN8720A PHY hardware reset, receives 100Mbps Ethernet packet
//              streams over RMII, depacketizes stock/crypto market data, displays
//              real-time telemetry on LEDs / 7-Segment display, and outputs 
//              Q8.24 stock price streams to downstream FPGA engines.
// ============================================================================

`timescale 1ns / 1ps

module nexys_a7_eth_top (
    input  logic        CLK100MHZ,   // On-board 100 MHz master clock (pin E3)
    input  logic        CPU_RESETN,  // CPU Reset button (Active Low, pin C12)
    // LAN8720A RMII Ethernet PHY Signals
    output logic        ETH_REFCLK,  // 50 MHz RMII Reference Clock to PHY (pin E9)
    input  logic        ETH_CRSDV,   // Carrier Sense / Rx Data Valid (pin D9)
    input  logic        ETH_RXERR,   // Rx Error (pin C10)
    input  logic [1:0]  ETH_RXD,     // Rx Data [1:0] (pins D10, C11)
    output logic        ETH_TXEN,    // Tx Enable (pin B9)
    output logic [1:0]  ETH_TXD,     // Tx Data [1:0] (pins A10, A8)
    output logic        ETH_RSTN,    // Hardware Reset to PHY (Active Low, pin B8)
    output logic        ETH_MDC,     // Management Data Clock (pin C9)
    inout  wire         ETH_MDIO,    // Management Data IO (pin A9)
    // Board UI Inputs / Outputs
    input  logic [15:0] SW,          // 16 On-board switches
    output logic [15:0] LED,         // 16 On-board LEDs
    output logic [7:0]  AN,          // 8 7-Segment digit anodes
    output logic [6:0]  SEG,         // 7-Segment cathodes
    // Downstream FPGA Engine Output Stream Interface (100Mbps Line Rate)
    output logic        out_stock_valid,
    output logic [31:0] out_spot_price,
    output logic [31:0] out_futures_price,
    output logic [7:0]  out_flags,
    output logic [31:0] out_seq_num
);

    // Unused Ethernet TX & Management Pins (Static defaults)
    assign ETH_TXEN = 1'b0;
    assign ETH_TXD  = 2'b00;
    assign ETH_MDC  = 1'b0;
    assign ETH_MDIO = 1'bZ;

    // ------------------------------------------------------------------------
    // Clock Synthesis via Xilinx MMCME2_BASE Primitive
    // ------------------------------------------------------------------------
    logic clk_sys;       // 100 MHz System Clock
    logic clk_50mhz;     // 50 MHz RMII Reference Clock
    logic mmcm_fb;       // MMCM Feedback Clock
    logic mmcm_locked;   // MMCM Locked Indicator

    MMCME2_BASE #(
        .BANDWIDTH("OPTIMIZED"),
        .CLKOUT0_DIVIDE_F(10.0),    // 1000 MHz VCO / 10 = 100 MHz (CLKOUT0)
        .CLKOUT1_DIVIDE(20),        // 1000 MHz VCO / 20 = 50 MHz  (CLKOUT1)
        .CLKOUT0_PHASE(0.0),
        .CLKOUT1_PHASE(0.0),
        .CLKIN1_PERIOD(10.0),       // 100 MHz input (10 ns period)
        .CLKFBOUT_MULT_F(10.0),     // 100 MHz * 10 = 1000 MHz VCO
        .DIVCLK_DIVIDE(1)
    ) mmcm_inst (
        .CLKOUT0(clk_sys),
        .CLKOUT1(clk_50mhz),
        .CLKOUT2(), .CLKOUT3(), .CLKOUT4(), .CLKOUT5(), .CLKOUT6(),
        .CLKFBOUT(mmcm_fb),
        .CLKFBIN(mmcm_fb),
        .CLKIN1(CLK100MHZ),
        .PWRDWN(1'b0),
        .RST(!CPU_RESETN),
        .LOCKED(mmcm_locked)
    );

    // Drive LAN8720A 50 MHz RMII Reference Clock
    assign ETH_REFCLK = clk_50mhz;

    // ------------------------------------------------------------------------
    // PHY Hardware Reset Controller
    // Holds ETH_RSTN low for ~50 ms after MMCM locks to guarantee PHY initialization
    // ------------------------------------------------------------------------
    logic [22:0] rst_cnt;
    logic        phy_rst_n;

    always_ff @(posedge clk_50mhz or negedge mmcm_locked) begin
        if (!mmcm_locked) begin
            rst_cnt   <= 23'd0;
            phy_rst_n <= 1'b0;
        end else begin
            if (rst_cnt < 23'd2_500_000) begin // 2.5 million cycles @ 50 MHz = 50 ms
                rst_cnt   <= rst_cnt + 1'b1;
                phy_rst_n <= 1'b0;
            end else begin
                phy_rst_n <= 1'b1;
            end
        end
    end

    assign ETH_RSTN = phy_rst_n;

    // Global Active-Low Synchronized System Reset
    logic sys_rst_n;
    assign sys_rst_n = mmcm_locked & phy_rst_n;

    // ------------------------------------------------------------------------
    // RMII Receiver Module
    // ------------------------------------------------------------------------
    logic [7:0] rx_byte;
    logic       rx_valid;
    logic       rx_last;
    logic       rx_error;

    rmii_rx rmii_rx_inst (
        .clk_50mhz (clk_50mhz),
        .rst_n     (sys_rst_n),
        .eth_crs_dv(ETH_CRSDV),
        .eth_rxd   (ETH_RXD),
        .rx_byte   (rx_byte),
        .rx_valid  (rx_valid),
        .rx_last   (rx_last),
        .rx_error  (rx_error)
    );

    // ------------------------------------------------------------------------
    // Cut-Through Ethernet / IP / UDP Packet Stripper Module
    // ------------------------------------------------------------------------
    logic [31:0] rx_frame_cnt;
    logic [31:0] stock_frame_cnt;
    logic [31:0] drop_cnt;

    eth_packet_stripper #(
        .TARGET_MAC(48'hFFFFFFFFFFFF),
        .TARGET_UDP_PORT(16'd12345)
    ) stripper_inst (
        .clk             (clk_50mhz),
        .rst_n           (sys_rst_n),
        .rx_byte         (rx_byte),
        .rx_valid        (rx_valid),
        .rx_last         (rx_last),
        .rx_error        (rx_error),
        .stock_data_valid(out_stock_valid),
        .spot_price      (out_spot_price),
        .futures_price   (out_futures_price),
        .flags           (out_flags),
        .seq_num         (out_seq_num),
        .rx_frame_cnt    (rx_frame_cnt),
        .stock_frame_cnt (stock_frame_cnt),
        .drop_cnt        (drop_cnt)
    );

    // ------------------------------------------------------------------------
    // Board UI Outputs (LEDs and 7-Segment Display)
    // ------------------------------------------------------------------------
    // LEDs: Display Ethernet receiving status, validity flags, and low 8 bits of stock frame count
    assign LED[0]     = ETH_CRSDV;               // Active RMII carrier
    assign LED[1]     = out_stock_valid;         // High when stock data valid
    assign LED[2]     = out_flags[0];            // Spot price valid flag
    assign LED[3]     = out_flags[1];            // Futures price valid flag
    assign LED[7:4]   = out_seq_num[3:0];        // Low 4 bits of frame sequence
    assign LED[15:8]  = stock_frame_cnt[7:0];    // Low 8 bits of stock frame count

    // Display Selection via Switches:
    // SW[1:0] == 2'b00 : Display Spot Price (Hex)
    // SW[1:0] == 2'b01 : Display Futures Price (Hex)
    // SW[1:0] == 2'b10 : Display Stock Frame Count
    // SW[1:0] == 2'b11 : Display Total RX Frame Count
    logic [31:0] display_data;

    always_comb begin
        case (SW[1:0])
            2'b00: display_data = out_spot_price;
            2'b01: display_data = out_futures_price;
            2'b10: display_data = stock_frame_cnt;
            2'b11: display_data = rx_frame_cnt;
        endcase
    end

    seven_seg_display seg_inst (
        .clk        (clk_50mhz),
        .rst_n      (sys_rst_n),
        .display_val(display_data),
        .anode      (AN),
        .cathode    (SEG)
    );

endmodule
