// ============================================================================
// File: eth_packet_stripper.sv
// Target Board: Digilent Nexys A7 (Artix-7 XC7A100T)
// Description: Ultra low latency cut-through Ethernet / IP / UDP header stripper
//              and stock data frame extractor. Receives 8-bit stream bytes from
//              rmii_rx, strips headers on-the-fly with 0 frame buffering delay,
//              and outputs Q8.24 stock price data directly at 100 Mbps line rate
//              to downstream engine modules.
// ============================================================================

`timescale 1ns / 1ps

module eth_packet_stripper #(
    parameter [47:0] TARGET_MAC      = 48'hFFFFFFFFFFFF, // Broadcast / Accept all if FFF...
    parameter [15:0] TARGET_UDP_PORT = 16'd12345        // Target UDP Port for Stock Data
)(
    input  logic        clk,              // 50 MHz RMII or 100 MHz System Clock
    input  logic        rst_n,            // Active low reset
    // Stream byte input from rmii_rx
    input  logic [7:0]  rx_byte,          // 8-bit streaming byte
    input  logic        rx_valid,         // Byte valid pulse
    input  logic        rx_last,          // End of packet pulse
    input  logic        rx_error,         // Rx error pulse
    // Output stock data interface to downstream FPGA modules (100 Mbps line-rate)
    output logic        stock_data_valid, // High for 1 cycle when stock frame is parsed
    output logic [31:0] spot_price,       // Q8.24 signed fixed-point spot price
    output logic [31:0] futures_price,    // Q8.24 signed fixed-point futures price
    output logic [7:0]  flags,            // Bit 0: spot valid, Bit 1: futures valid
    output logic [31:0] seq_num,          // Frame sequence number / timestamp
    // Status and telemetry counters
    output logic [31:0] rx_frame_cnt,     // Total Ethernet frames received
    output logic [31:0] stock_frame_cnt,  // Total valid stock data frames parsed
    output logic [31:0] drop_cnt          // Total dropped frames (non-UDP / invalid port)
);

    // State machine for Ethernet packet depacketization
    typedef enum logic [3:0] {
        ST_IDLE,
        ST_ETH_HEADER,
        ST_IP_HEADER,
        ST_UDP_HEADER,
        ST_PAYLOAD_SEQ,
        ST_PAYLOAD_FLAGS,
        ST_PAYLOAD_SPOT,
        ST_PAYLOAD_FUTURES,
        ST_IGNORE_REST
    } state_t;

    state_t state;

    // Header Byte Counter
    logic [15:0] byte_cnt;

    // Filter Registers
    logic [15:0] ethertype;
    logic [7:0]  ip_protocol;
    logic [15:0] udp_dst_port;

    // Payload Temporary Shift Registers
    logic [31:0] temp_seq;
    logic [7:0]  temp_flags;
    logic [31:0] temp_spot;
    logic [31:0] temp_futures;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state            <= ST_IDLE;
            byte_cnt         <= 16'd0;
            ethertype        <= 16'd0;
            ip_protocol      <= 8'd0;
            udp_dst_port     <= 16'd0;
            stock_data_valid <= 1'b0;
            spot_price       <= 32'sd0;
            futures_price    <= 32'sd0;
            flags            <= 8'd0;
            seq_num          <= 32'd0;
            rx_frame_cnt     <= 32'd0;
            stock_frame_cnt  <= 32'd0;
            drop_cnt         <= 32'd0;
            temp_seq         <= 32'd0;
            temp_flags       <= 8'd0;
            temp_spot        <= 32'd0;
            temp_futures     <= 32'd0;
        end else begin
            // Default pulse signal
            stock_data_valid <= 1'b0;

            if (rx_error) begin
                state    <= ST_IDLE;
                byte_cnt <= 16'd0;
                drop_cnt <= drop_cnt + 1'b1;
            end else if (rx_last) begin
                state        <= ST_IDLE;
                byte_cnt     <= 16'd0;
                rx_frame_cnt <= rx_frame_cnt + 1'b1;
            end else if (rx_valid) begin
                byte_cnt <= byte_cnt + 1'b1;

                case (state)
                    ST_IDLE: begin
                        byte_cnt <= 16'd1;
                        state    <= ST_ETH_HEADER;
                    end

                    ST_ETH_HEADER: begin
                        // Ethernet Header (14 bytes total: 0-5 Dst MAC, 6-11 Src MAC, 12-13 EtherType)
                        if (byte_cnt == 16'd12) begin
                            ethertype[15:8] <= rx_byte;
                        end else if (byte_cnt == 16'd13) begin
                            ethertype[7:0] <= rx_byte;
                            if ({ethertype[15:8], rx_byte} == 16'h0800) begin // IPv4
                                state <= ST_IP_HEADER;
                            end else begin
                                state    <= ST_IGNORE_REST;
                                drop_cnt <= drop_cnt + 1'b1;
                            end
                        end
                    end

                    ST_IP_HEADER: begin
                        // IPv4 Header (20 bytes: 14 to 33)
                        // Protocol is byte 23 (offset 9 in IP header)
                        if (byte_cnt == 16'd23) begin
                            ip_protocol <= rx_byte;
                            if (rx_byte != 8'h11) begin // 0x11 = UDP
                                state    <= ST_IGNORE_REST;
                                drop_cnt <= drop_cnt + 1'b1;
                            end
                        end else if (byte_cnt == 16'd33) begin
                            state <= ST_UDP_HEADER;
                        end
                    end

                    ST_UDP_HEADER: begin
                        // UDP Header (8 bytes: 34 to 41)
                        // Destination Port is bytes 36-37
                        if (byte_cnt == 16'd36) begin
                            udp_dst_port[15:8] <= rx_byte;
                        end else if (byte_cnt == 16'd37) begin
                            udp_dst_port[7:0] <= rx_byte;
                            if ({udp_dst_port[15:8], rx_byte} == TARGET_UDP_PORT) begin
                                state <= ST_PAYLOAD_SEQ;
                            end else begin
                                state    <= ST_IGNORE_REST;
                                drop_cnt <= drop_cnt + 1'b1;
                            end
                        end else if (byte_cnt == 16'd41) begin
                            state <= ST_PAYLOAD_SEQ;
                        end
                    end

                    ST_PAYLOAD_SEQ: begin
                        // 4 Bytes Sequence Number / Timestamp (bytes 42 to 45)
                        temp_seq <= {temp_seq[23:0], rx_byte};
                        if (byte_cnt == 16'd45) begin
                            state <= ST_PAYLOAD_FLAGS;
                        end
                    end

                    ST_PAYLOAD_FLAGS: begin
                        // 1 Byte Flags (byte 46)
                        temp_flags <= rx_byte;
                        state      <= ST_PAYLOAD_SPOT;
                    end

                    ST_PAYLOAD_SPOT: begin
                        // 4 Bytes Spot Price Q8.24 (bytes 47 to 50)
                        temp_spot <= {temp_spot[23:0], rx_byte};
                        if (byte_cnt == 16'd50) begin
                            state <= ST_PAYLOAD_FUTURES;
                        end
                    end

                    ST_PAYLOAD_FUTURES: begin
                        // 4 Bytes Futures Price Q8.24 (bytes 51 to 54)
                        temp_futures <= {temp_futures[23:0], rx_byte};
                        if (byte_cnt == 16'd54) begin
                            // Stock payload parsed! Emit output immediately with zero delay
                            stock_data_valid <= 1'b1;
                            spot_price       <= temp_spot;
                            futures_price    <= {temp_futures[23:0], rx_byte};
                            flags            <= temp_flags;
                            seq_num          <= temp_seq;
                            stock_frame_cnt  <= stock_frame_cnt + 1'b1;
                            state            <= ST_IGNORE_REST;
                        end
                    end

                    ST_IGNORE_REST: begin
                        // Consume remaining padding/CRC bytes until rx_last
                    end

                    default: state <= ST_IDLE;
                endcase
            end
        end
    end

endmodule
