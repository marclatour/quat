# QuatStore Promoter Header v0.1

Fixed-size promoter for quaternary operons.

- Promoter length: `32` quats
- Terminator length: `4` quats
- Alphabet: symbols `0..3` only

## Field Map

- `P[0..1]`: magic (`3,1`)
- `P[2]`: version
- `P[3]`: role (`1=weights`, `2=activations`, `3=state`)
- `P[4]`: dtype (`0` for Q1 symbols)
- `P[5..6]`: payload length (base-4 uint)
- `P[7..8]`: shape A
- `P[9..10]`: shape B
- `P[11..14]`: symbol contract id
- `P[15..18]`: noise contract id
- `P[19]`: target symbol
- `P[20]`: update rule
- `P[21]`: residency hint
- `P[22..25]`: address genome
- `P[26..29]`: address group
- `P[30]`: promoter CRC (`sum(P[0..29]) mod 4`)
- `P[31]`: flags (`0=none`, `1=edge-seen`, `3=violation-seen`)

## Terminator

- `T[0..2]`: weighted payload checksum in base-4
- `T[3]`: terminator magic (`2`)

Checksum algorithm is implemented in `quat/store.py`.
