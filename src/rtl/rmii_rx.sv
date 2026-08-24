// ============================================================================
// File: rmii_rx.sv
// Target Board: Digilent Nexys A7 (Artix-7 XC7A100T)
// PHY: Microchip / SMSC LAN8720A RMII Ethernet PHY
// Description: Low-latency RMII receiver interface. Converts 2-bit dibit RX
//              stream at 50 MHz RMII reference clock into byte-aligned 8-bit
//              output streams at 100 Mbps line rate.
// ============================================================================

`timescale 1ns / 1ps

module rmii_rx (
    input  logic       clk_50mhz,    // RMII 50 MHz reference clock
    input  logic       rst_n,        // Active low reset
    // RMII PHY signals
    input  logic       eth_crs_dv,   // Carrier Sense / Rx Data Valid
    input  logic [1:0] eth_rxd,      // Rx Data dibits [1:0]
    // Stream byte output interface
    output logic [7:0] rx_byte,      // Aligned received byte
    output logic       rx_valid,     // High for 1 cycle when rx_byte is valid
    output logic       rx_last,      // High for 1 cycle at end of Ethernet packet
    output logic       rx_error      // High if alignment error or premature drop
);

    // Synchronize eth_crs_dv and eth_rxd to clk_50mhz domain
    logic       crs_dv_q, crs_dv_qq;
    logic [1:0] rxd_q, rxd_qq;

    always_ff @(posedge clk_50mhz or negedge rst_n) begin
        if (!rst_n) begin
            crs_dv_q  <= 1'b0;
            crs_dv_qq <= 1'b0;
            rxd_q     <= 2'b00;
            rxd_qq    <= 2'b00;
        end else begin
            crs_dv_q  <= eth_crs_dv;
            crs_dv_qq <= crs_dv_q;
            rxd_q     <= eth_rxd;
            rxd_qq    <= rxd_q;
        end
    end

    // Internal state
    typedef enum logic [1:0] {
        STATE_SEARCH_SFD,
        STATE_RECEIVING,
        STATE_END_FRAME
    } state_t;

    state_t state;

    logic [7:0] shift_reg;
    logic [1:0] dibit_cnt;
    logic       aligned;

    always_ff @(posedge clk_50mhz or negedge rst_n) begin
        if (!rst_n) begin
            state     <= STATE_SEARCH_SFD;
            shift_reg <= 8'h00;
            dibit_cnt <= 2'b00;
            rx_byte   <= 8'h00;
            rx_valid  <= 1'b0;
            rx_last   <= 1'b0;
            rx_error  <= 1'b0;
            aligned   <= 1'b0;
        end else begin
            // Default pulse signals
            rx_valid <= 1'b0;
            rx_last  <= 1'b0;
            rx_error <= 1'b0;

            if (!crs_dv_qq) begin
                // No active carrier
                if (state == STATE_RECEIVING) begin
                    state   <= STATE_SEARCH_SFD;
                    rx_last <= 1'b1;
                    if (dibit_cnt != 2'b00) begin
                        rx_error <= 1'b1; // Incomplete byte on packet end
                    end
                end else begin
                    state <= STATE_SEARCH_SFD;
                end
                dibit_cnt <= 2'b00;
                aligned   <= 1'b0;
            end else begin
                // Shift in LSB dibit first: {rxd_qq[1:0], shift_reg[7:2]}
                shift_reg <= {rxd_qq[1:0], shift_reg[7:2]};

                case (state)
                    STATE_SEARCH_SFD: begin
                        // Search for SFD byte (0xD5 = 8'b11010101)
                        // With LSB first shifting: {rxd_qq[1:0], shift_reg[7:2]} matching 0xD5
                        if ({rxd_qq[1:0], shift_reg[7:2]} == 8'hD5) begin
                            state     <= STATE_RECEIVING;
                            dibit_cnt <= 2'b00;
                            aligned   <= 1'b1;
                        end
                    end

                    STATE_RECEIVING: begin
                        dibit_cnt <= dibit_cnt + 1'b1;
                        if (dibit_cnt == 2'b11) begin
                            // Full byte assembled!
                            rx_byte  <= {rxd_qq[1:0], shift_reg[7:2]};
                            rx_valid <= 1'b1;
                        end
                    end

                    default: state <= STATE_SEARCH_SFD;
                endcase
            end
        end
    end

endmodule
