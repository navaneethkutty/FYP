// ============================================================================
// File: tb_eth_packet_stripper.sv
// Target Simulator: Vivado Simulator / Icarus Verilog / ModelSim
// Description: Comprehensive SystemVerilog testbench for low-latency RMII
//              receiver and cut-through Ethernet packet depacketizer.
// ============================================================================

`timescale 1ns / 1ps

module tb_eth_packet_stripper;

    // Testbench Clock & Reset Signals
    logic clk;
    logic rst_n;

    // RMII Interface Signals
    logic       eth_crs_dv;
    logic [1:0] eth_rxd;

    // Stripper Output Signals
    logic        stock_data_valid;
    logic [31:0] spot_price;
    logic [31:0] futures_price;
    logic [7:0]  flags;
    logic [31:0] seq_num;
    logic [31:0] rx_frame_cnt;
    logic [31:0] stock_frame_cnt;
    logic [31:0] drop_cnt;

    // Internal RMII byte output for probing
    logic [7:0] rx_byte;
    logic       rx_valid;
    logic       rx_last;
    logic       rx_error;

    // Instantiate RMII Receiver
    rmii_rx rmii_rx_inst (
        .clk_50mhz (clk),
        .rst_n     (rst_n),
        .eth_crs_dv(eth_crs_dv),
        .eth_rxd   (eth_rxd),
        .rx_byte   (rx_byte),
        .rx_valid  (rx_valid),
        .rx_last   (rx_last),
        .rx_error  (rx_error)
    );

    // Instantiate Ethernet Packet Stripper
    eth_packet_stripper #(
        .TARGET_MAC(48'hFFFFFFFFFFFF),
        .TARGET_UDP_PORT(16'd12345)
    ) stripper_inst (
        .clk             (clk),
        .rst_n           (rst_n),
        .rx_byte         (rx_byte),
        .rx_valid        (rx_valid),
        .rx_last         (rx_last),
        .rx_error        (rx_error),
        .stock_data_valid(stock_data_valid),
        .spot_price      (spot_price),
        .futures_price   (futures_price),
        .flags           (flags),
        .seq_num         (seq_num),
        .rx_frame_cnt    (rx_frame_cnt),
        .stock_frame_cnt (stock_frame_cnt),
        .drop_cnt        (drop_cnt)
    );

    // 50 MHz Clock Generator (20 ns period)
    always #10 clk = ~clk;

    // Helper Task: Stream a raw byte vector as 2-bit dibits over RMII
    task send_rmii_frame(input byte frame[]);
        integer i;
        begin
            @(posedge clk);
            eth_crs_dv <= 1'b1;

            // Stream Preamble (7 x 0x55) and SFD (1 x 0xD5)
            for (i = 0; i < 7; i = i + 1) begin
                send_byte(8'h55);
            end
            send_byte(8'hD5);

            // Stream Frame Payload
            for (i = 0; i < frame.size(); i = i + 1) begin
                send_byte(frame[i]);
            end

            @(posedge clk);
            eth_crs_dv <= 1'b0;
            eth_rxd    <= 2'b00;
            repeat (10) @(posedge clk);
        end
    endtask

    // Helper Task: Send 1 Byte over RMII as 4 LSB-first dibits
    task send_byte(input [7:0] b);
        begin
            eth_rxd <= b[1:0]; @(posedge clk);
            eth_rxd <= b[3:2]; @(posedge clk);
            eth_rxd <= b[5:4]; @(posedge clk);
            eth_rxd <= b[7:6]; @(posedge clk);
        end
    endtask

    // Main Test Stimulus Procedure
    initial begin
        clk        = 1'b0;
        rst_n      = 1'b0;
        eth_crs_dv = 1'b0;
        eth_rxd    = 2'b00;

        $display("==========================================================");
        $display("  STARTING SYSTEMVERILOG RMII ETH PACKET STRIPPER TESTBENCH ");
        $display("==========================================================");

        // Reset Pulse
        repeat (5) @(posedge clk);
        rst_n = 1'b1;
        repeat (5) @(posedge clk);

        // Construct Test Ethernet Packet containing UDP Stock Data Frame:
        // Ethernet Header: Dst MAC (6B), Src MAC (6B), EtherType IPv4 0x0800 (2B)
        // IP Header: IPv4 20B (Protocol UDP 0x11, Dst IP 192.168.1.50)
        // UDP Header: 8B (Dst Port 12345 = 0x3039)
        // Payload: Seq=0x00000001 (4B), Flags=0x03 (1B), Spot=0x0B0D1B00 (4B), Futures=0x0B0D3B00 (4B)
        begin
            byte test_pkt[] = '{
                // Ethernet Header (14B)
                8'hFF, 8'hFF, 8'hFF, 8'hFF, 8'hFF, 8'hFF, // Dst MAC
                8'h00, 8'h11, 8'h22, 8'h33, 8'h44, 8'h55, // Src MAC
                8'h08, 8'h00,                             // EtherType IPv4

                // IPv4 Header (20B)
                8'h45, 8'h00,                             // Version/IHL, TOS
                8'h00, 8'h29,                             // Total Length 41 bytes (20 IP + 8 UDP + 13 Payload)
                8'h12, 8'h34,                             // Identification
                8'h00, 8'h00,                             // Flags / Frag Offset
                8'h40, 8'h11,                             // TTL (64), Protocol UDP (17)
                8'h00, 8'h00,                             // Header Checksum
                8'hC0, 8'hA8, 8'h01, 8'h0A,                 // Src IP: 192.168.1.10
                8'hC0, 8'hA8, 8'h01, 8'h32,                 // Dst IP: 192.168.1.50

                // UDP Header (8B)
                8'h30, 8'h39,                             // Src Port: 12345
                8'h30, 8'h39,                             // Dst Port: 12345
                8'h00, 8'h15,                             // UDP Length: 21 bytes (8 UDP + 13 Payload)
                8'h00, 8'h00,                             // Checksum

                // Stock Data Payload (13B)
                8'h00, 8'h00, 8'h00, 8'h01,                 // Seq Num: 1
                8'h03,                                     // Flags: Spot & Futures valid
                8'h0B, 8'h0D, 8'h1B, 8'h00,                 // BTC Spot Q8.24 (0x0B0D1B00)
                8'h0B, 8'h0D, 8'h3B, 8'h00                  // BTC Futures Q8.24 (0x0B0D3B00)
            };

            $display("[TB] Transmitting Test Stock Data UDP Frame over RMII...");
            send_rmii_frame(test_pkt);
        end

        // Wait and check results
        repeat (10) @(posedge clk);

        if (stock_frame_cnt == 1 && spot_price == 32'h0B0D1B00 && futures_price == 32'h0B0D3B00) begin
            $display("[SUCCESS] Packet successfully parsed in cut-through mode!");
            $display("          Spot Price    : 0x%08X", spot_price);
            $display("          Futures Price : 0x%08X", futures_price);
            $display("          Flags         : 0x%02X", flags);
            $display("          Seq Num       : %0d", seq_num);
        end else begin
            $display("[ERROR] Packet parsing failed!");
            $display("        Stock Frame Count : %0d (expected 1)", stock_frame_cnt);
            $display("        Spot Price        : 0x%08X (expected 0x0B0D1B00)", spot_price);
            $display("        Futures Price     : 0x%08X (expected 0x0B0D3B00)", futures_price);
        end

        $finish;
    end

endmodule
