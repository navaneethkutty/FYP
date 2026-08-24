// ============================================================================
// File: seven_seg_display.sv
// Target Board: Digilent Nexys A7 (Artix-7 XC7A100T)
// Description: 8-digit multiplexed 7-segment display controller for Nexys A7.
//              Displays 32-bit hex values across the 8 digits with configurable
//              refresh frequency (~1 kHz per digit multiplexing).
// ============================================================================

`timescale 1ns / 1ps

module seven_seg_display (
    input  logic        clk,        // System Clock (e.g. 50 MHz or 100 MHz)
    input  logic        rst_n,      // Active low reset
    input  logic [31:0] display_val,// 32-bit value to display (8 hex digits)
    output logic [7:0]  anode,      // Active-low digit anodes AN[7:0]
    output logic [6:0]  cathode     // Active-low segment cathodes SEG[6:0] (CA..CG)
);

    // Refresh Counter (creates ~1 kHz multiplexing frequency from 50/100 MHz clock)
    logic [16:0] refresh_cnt;
    logic [2:0]  digit_select;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            refresh_cnt  <= 17'd0;
            digit_select <= 3'd0;
        end else begin
            refresh_cnt <= refresh_cnt + 1'b1;
            digit_select <= refresh_cnt[16:14]; // Cycle through digits 0..7
        end
    end

    // Hex Digit Extractor
    logic [3:0] current_hex;

    always_comb begin
        case (digit_select)
            3'd0: current_hex = display_val[3:0];
            3'd1: current_hex = display_val[7:4];
            3'd2: current_hex = display_val[11:8];
            3'd3: current_hex = display_val[15:12];
            3'd4: current_hex = display_val[19:16];
            3'd5: current_hex = display_val[23:20];
            3'd6: current_hex = display_val[27:24];
            3'd7: current_hex = display_val[31:28];
        endcase
    end

    // Anode Decoder (Active-Low)
    always_comb begin
        anode = 8'hFF;
        anode[digit_select] = 1'b0;
    end

    // 7-Segment Cathode Decoder (Active-Low: 0 = LED ON, 1 = LED OFF)
    // Segments: {g, f, e, d, c, b, a}
    always_comb begin
        case (current_hex)
            4'h0: cathode = 7'b1000000; // 0
            4'h1: cathode = 7'b1111001; // 1
            4'h2: cathode = 7'b0100100; // 2
            4'h3: cathode = 7'b0110000; // 3
            4'h4: cathode = 7'b0011001; // 4
            4'h5: cathode = 7'b0100010; // 5
            4'h6: cathode = 7'b0000010; // 6
            4'h7: cathode = 7'b1111000; // 7
            4'h8: cathode = 7'b0000000; // 8
            4'h9: cathode = 7'b0100000; // 9
            4'hA: cathode = 7'b0001000; // A
            4'hB: cathode = 7'b0000011; // b
            4'hC: cathode = 7'b1000110; // C
            4'hD: cathode = 7'b0100001; // d
            4'hE: cathode = 7'b0000110; // E
            4'hF: cathode = 7'b0001110; // F
            default: cathode = 7'b1111111;
        endcase
    end

endmodule
