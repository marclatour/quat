// QuatBridge FPGA Controller v0.1
// Drives 4 quaternary voltage levels and snaps analog input back to symbols.
// Target: Digilent Arty A7 (XC7A35T), 100 MHz clk assumed.

`timescale 1ns / 1ps

module quatbridge_controller #(
    parameter CLK_FREQ  = 100_000_000,
    parameter PWM_RES   = 10,
    parameter VREF_MV   = 3300,
    parameter GUARD_PCT = 5
) (
    input  wire                 clk,
    input  wire                 rst_n,

    // Quaternary control interface.
    input  wire [1:0]           quat_cmd,        // 00=nop, 01=set_output, 10=read_input, 11=reset
    input  wire [1:0]           quat_symbol_in,  // Symbol to output (0-3)
    output reg  [1:0]           quat_symbol_out, // Snapped symbol from input
    output reg                  edge_event,      // Guard band hit
    output reg                  violation,       // Outside all windows

    // Analog I/O.
    output wire                 pwm_out,         // PWM for DAC (4 levels)
    input  wire [11:0]          adc_in,          // 12-bit ADC reading (0-4095 for 0-VREF)

    // Debug/status.
    output reg  [3:0]           status_led       // {violation, edge_event, symbol[1:0]}
);

// -----------------------------------------------------------------------------
// Internal signals
// -----------------------------------------------------------------------------
reg [1:0] current_symbol;
reg [PWM_RES-1:0] pwm_counter;
reg [PWM_RES-1:0] pwm_threshold;

reg [1:0] next_current_symbol;
reg [1:0] next_quat_symbol_out;
reg       next_edge_event;
reg       next_violation;
reg [3:0] next_status_led;

wire [9:0] adc_norm = adc_in[11:2]; // 4095 -> 1023

localparam integer PWM_MAX = (1 << PWM_RES) - 1;
localparam integer GAP_W   = (1024 * GUARD_PCT) / 100;
localparam integer EDGE_W  = GAP_W;

// Symbol windows in normalized ADC units (0-1023), with interior guard gaps.
localparam integer WINDOW_0_LO = 0;
localparam integer WINDOW_0_HI = 256 - GAP_W;
localparam integer WINDOW_1_LO = 256 + GAP_W;
localparam integer WINDOW_1_HI = 512 - GAP_W;
localparam integer WINDOW_2_LO = 512 + GAP_W;
localparam integer WINDOW_2_HI = 768 - GAP_W;
localparam integer WINDOW_3_LO = 768 + GAP_W;
localparam integer WINDOW_3_HI = 1023;

localparam integer WINDOW_0_CENTER = (WINDOW_0_LO + WINDOW_0_HI) / 2;
localparam integer WINDOW_1_CENTER = (WINDOW_1_LO + WINDOW_1_HI) / 2;
localparam integer WINDOW_2_CENTER = (WINDOW_2_LO + WINDOW_2_HI) / 2;
localparam integer WINDOW_3_CENTER = (WINDOW_3_LO + WINDOW_3_HI) / 2;

localparam [PWM_RES-1:0] PWM_DUTY_0 = (WINDOW_0_CENTER * PWM_MAX) / 1023;
localparam [PWM_RES-1:0] PWM_DUTY_1 = (WINDOW_1_CENTER * PWM_MAX) / 1023;
localparam [PWM_RES-1:0] PWM_DUTY_2 = (WINDOW_2_CENTER * PWM_MAX) / 1023;
localparam [PWM_RES-1:0] PWM_DUTY_3 = (WINDOW_3_CENTER * PWM_MAX) / 1023;

// Guard sizing sanity: each quarter is 256 counts, so total shrink must stay below it.
`ifndef SYNTHESIS
initial begin
    if ((GUARD_PCT < 0) || ((2 * GAP_W) >= 256)) begin
        $display("ERROR(quatbridge_controller): GUARD_PCT=%0d is invalid; require 0 <= GUARD_PCT and 2*GAP_W < 256", GUARD_PCT);
        $finish;
    end
end
`endif

// -----------------------------------------------------------------------------
// PWM output generation
// -----------------------------------------------------------------------------
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        pwm_counter   <= {PWM_RES{1'b0}};
        pwm_threshold <= {PWM_RES{1'b0}};
    end else begin
        pwm_counter <= pwm_counter + 1'b1;
        case (current_symbol)
            2'b00: pwm_threshold <= PWM_DUTY_0;
            2'b01: pwm_threshold <= PWM_DUTY_1;
            2'b10: pwm_threshold <= PWM_DUTY_2;
            2'b11: pwm_threshold <= PWM_DUTY_3;
            default: pwm_threshold <= PWM_DUTY_0;
        endcase
    end
end

assign pwm_out = (pwm_counter < pwm_threshold);

// -----------------------------------------------------------------------------
// Command decoder (combinational next-state)
// -----------------------------------------------------------------------------
always @* begin
    next_current_symbol  = current_symbol;
    next_quat_symbol_out = quat_symbol_out;
    next_edge_event      = 1'b0;
    next_violation       = 1'b0;

    case (quat_cmd)
        2'b00: begin
            // NOP
        end
        2'b01: begin
            // SET_OUTPUT
            next_current_symbol = quat_symbol_in;
        end
        2'b10: begin
            // READ_INPUT: classify only if inside a valid window.
            // Any guard-gap value becomes a contract violation.
            if ((adc_norm >= WINDOW_0_LO) && (adc_norm <= WINDOW_0_HI)) begin
                next_quat_symbol_out = 2'b00;
                next_edge_event = (adc_norm >= (WINDOW_0_HI - EDGE_W));
            end else if ((adc_norm >= WINDOW_1_LO) && (adc_norm <= WINDOW_1_HI)) begin
                next_quat_symbol_out = 2'b01;
                next_edge_event = (adc_norm <= (WINDOW_1_LO + EDGE_W)) ||
                                  (adc_norm >= (WINDOW_1_HI - EDGE_W));
            end else if ((adc_norm >= WINDOW_2_LO) && (adc_norm <= WINDOW_2_HI)) begin
                next_quat_symbol_out = 2'b10;
                next_edge_event = (adc_norm <= (WINDOW_2_LO + EDGE_W)) ||
                                  (adc_norm >= (WINDOW_2_HI - EDGE_W));
            end else if ((adc_norm >= WINDOW_3_LO) && (adc_norm <= WINDOW_3_HI)) begin
                next_quat_symbol_out = 2'b11;
                next_edge_event = (adc_norm <= (WINDOW_3_LO + EDGE_W));
            end else begin
                next_quat_symbol_out = 2'b00;
                next_violation = 1'b1;
            end
        end
        2'b11: begin
            // RESET
            next_current_symbol  = 2'b00;
            next_quat_symbol_out = 2'b00;
        end
        default: begin
            // Keep state stable.
        end
    endcase

    next_status_led = {next_violation, next_edge_event, next_quat_symbol_out};
end

// -----------------------------------------------------------------------------
// Registered control/status outputs
// -----------------------------------------------------------------------------
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        current_symbol  <= 2'b00;
        quat_symbol_out <= 2'b00;
        edge_event      <= 1'b0;
        violation       <= 1'b0;
        status_led      <= 4'b0000;
    end else begin
        current_symbol  <= next_current_symbol;
        quat_symbol_out <= next_quat_symbol_out;
        edge_event      <= next_edge_event;
        violation       <= next_violation;
        status_led      <= next_status_led;
    end
end

endmodule
