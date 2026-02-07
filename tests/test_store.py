"""Tests for QuatStore — operon roundtrip, promoter validation, checksum integrity."""

import random
import unittest

from quat.bridge import QuatBridgeContract
from quat.store import (
    PROMOTER_LENGTH,
    TERMINATOR_LENGTH,
    Operon,
    QuatCell,
    QuatMemory,
    QuatStore,
    make_promoter,
    make_terminator,
    parse_promoter,
    promoter_crc,
    verify_terminator,
)


class TestPromoterFields(unittest.TestCase):
    """Promoter field encoding and parsing."""

    def test_make_promoter_length(self) -> None:
        p = make_promoter(role=1, payload_len=4, shape_a=2, shape_b=2)
        self.assertEqual(len(p), PROMOTER_LENGTH)

    def test_magic_bytes(self) -> None:
        p = make_promoter(role=1, payload_len=4, shape_a=2, shape_b=2)
        self.assertEqual(p[0], 3)
        self.assertEqual(p[1], 1)

    def test_roundtrip_parse(self) -> None:
        p = make_promoter(
            role=2, payload_len=10, shape_a=3, shape_b=4,
            symbol_contract_id=5, noise_contract_id=6,
            target_q=1, update_rule=2, residency_hint=3,
            addr_genome=7, addr_group=8, dtype=1, version=1, flags=2,
        )
        fields = parse_promoter(p)
        self.assertEqual(fields["role"], 2)
        self.assertEqual(fields["payload_len"], 10)
        self.assertEqual(fields["shape_a"], 3)
        self.assertEqual(fields["shape_b"], 4)
        self.assertEqual(fields["symbol_contract_id"], 5)
        self.assertEqual(fields["noise_contract_id"], 6)
        self.assertEqual(fields["target_q"], 1)
        self.assertEqual(fields["update_rule"], 2)
        self.assertEqual(fields["residency_hint"], 3)
        self.assertEqual(fields["addr_genome"], 7)
        self.assertEqual(fields["addr_group"], 8)
        self.assertEqual(fields["dtype"], 1)
        self.assertEqual(fields["flags"], 2)

    def test_invalid_magic_raises(self) -> None:
        p = make_promoter(role=1, payload_len=4, shape_a=2, shape_b=2)
        bad = (0,) + p[1:]  # corrupt magic
        with self.assertRaises(ValueError):
            parse_promoter(bad)

    def test_invalid_crc_raises(self) -> None:
        p = make_promoter(role=1, payload_len=4, shape_a=2, shape_b=2)
        # Corrupt CRC at P[30]
        bad = p[:30] + ((p[30] + 1) % 4,) + p[31:]
        with self.assertRaises(ValueError):
            parse_promoter(bad)


class TestTerminator(unittest.TestCase):
    """Terminator checksum generation and verification."""

    def test_terminator_length(self) -> None:
        t = make_terminator((1, 2, 3))
        self.assertEqual(len(t), TERMINATOR_LENGTH)
        self.assertEqual(t[3], 2)  # TERM_MAGIC

    def test_verify_roundtrip(self) -> None:
        payload = (0, 1, 2, 3, 1, 2)
        t = make_terminator(payload)
        self.assertTrue(verify_terminator(payload, t))

    def test_corrupted_terminator_fails(self) -> None:
        payload = (1, 2, 3)
        t = make_terminator(payload)
        bad = ((t[0] + 1) % 4,) + t[1:]
        self.assertFalse(verify_terminator(payload, bad))


class TestOperonRoundtrip(unittest.TestCase):
    """Operon create → verify roundtrip."""

    def test_create_and_verify(self) -> None:
        p = make_promoter(role=1, payload_len=4, shape_a=2, shape_b=2)
        operon = Operon.create(p, (1, 0, 0, 1))
        self.assertTrue(operon.verify())

    def test_corrupted_payload_fails(self) -> None:
        p = make_promoter(role=1, payload_len=4, shape_a=2, shape_b=2)
        operon = Operon.create(p, (1, 0, 0, 1))
        # Corrupt one payload quat
        bad = Operon(
            promoter=operon.promoter,
            payload=(2, 0, 0, 1),
            terminator=operon.terminator,
        )
        self.assertFalse(bad.verify())

    def test_wrong_payload_length_fails(self) -> None:
        p = make_promoter(role=1, payload_len=4, shape_a=2, shape_b=2)
        operon = Operon.create(p, (1, 0, 0, 1))
        bad = Operon(
            promoter=operon.promoter,
            payload=(1, 0, 0),  # too short
            terminator=operon.terminator,
        )
        self.assertFalse(bad.verify())


class TestQuatStore(unittest.TestCase):
    """QuatStore write/read roundtrip."""

    def test_write_and_read(self) -> None:
        store = QuatStore()
        p = make_promoter(role=3, payload_len=2, shape_a=2, shape_b=0)
        operon = Operon.create(p, (1, 2))
        genome = (0, 0, 0, 0)

        self.assertTrue(store.write_operon(genome, operon))
        read = store.read_operon(genome, -1)
        self.assertIsNotNone(read)
        self.assertEqual(read.payload, (1, 2))
        self.assertTrue(read.verify())

    def test_write_invalid_operon_rejected(self) -> None:
        store = QuatStore()
        bad = Operon(promoter=(0,) * 32, payload=(1,), terminator=(0, 0, 0, 0))
        self.assertFalse(store.write_operon((0, 0, 0, 0), bad))


class TestQuatCell(unittest.TestCase):
    """QuatCell program and read."""

    def test_program_and_read_no_noise(self) -> None:
        contract = QuatBridgeContract.default()
        rng = random.Random(42)
        cell = QuatCell()
        cell.program(2, contract)
        self.assertEqual(cell.programmed_symbol, 2)
        self.assertAlmostEqual(cell.raw_conductance, 70.0)

        result = cell.read(contract, rng, sigma_fraction=0.0)
        self.assertEqual(result.symbol, 2)

    def test_drift_changes_conductance(self) -> None:
        contract = QuatBridgeContract.default()
        rng = random.Random(1)
        cell = QuatCell()
        cell.program(1, contract)
        g_before = cell.raw_conductance
        cell.apply_drift(contract, rng, drift_rate=1.0, elapsed=5.0)
        self.assertNotEqual(cell.raw_conductance, g_before)


class TestQuatMemory(unittest.TestCase):
    """QuatMemory operon-aware layout."""

    def test_program_and_read_block(self) -> None:
        contract = QuatBridgeContract.default()
        mem = QuatMemory(size=64, contract=contract, rng=random.Random(42), sigma_fraction=0.0)
        mem.program_block(0, [0, 1, 2, 3])
        results = mem.read_block(0, 4)
        syms = [r.symbol for r in results]
        self.assertEqual(syms, [0, 1, 2, 3])

    def test_write_and_read_operon(self) -> None:
        contract = QuatBridgeContract.default()
        mem = QuatMemory(size=256, contract=contract, rng=random.Random(42), sigma_fraction=0.0)
        p = make_promoter(role=1, payload_len=4, shape_a=2, shape_b=2)
        operon = Operon.create(p, (1, 0, 0, 1))
        self.assertTrue(mem.write_operon(0, operon))

        read_op = mem.read_operon(0)
        self.assertIsNotNone(read_op)
        self.assertEqual(read_op.payload, (1, 0, 0, 1))
        self.assertTrue(read_op.verify())

    def test_negative_address_rejected(self) -> None:
        contract = QuatBridgeContract.default()
        mem = QuatMemory(size=64, contract=contract, rng=random.Random(42), sigma_fraction=0.0)
        with self.assertRaises(IndexError):
            mem.program(-1, 0)
        with self.assertRaises(IndexError):
            mem.read(-1)

    def test_negative_start_write_operon_rejected(self) -> None:
        contract = QuatBridgeContract.default()
        mem = QuatMemory(size=256, contract=contract, rng=random.Random(42), sigma_fraction=0.0)
        p = make_promoter(role=1, payload_len=4, shape_a=2, shape_b=2)
        operon = Operon.create(p, (1, 0, 0, 1))
        self.assertFalse(mem.write_operon(-1, operon))

    def test_read_operon_too_small_memory_returns_none(self) -> None:
        contract = QuatBridgeContract.default()
        mem = QuatMemory(size=16, contract=contract, rng=random.Random(42), sigma_fraction=0.0)
        # Memory too small to hold a full operon (promoter alone is 32 quats)
        result = mem.read_operon(0)
        self.assertIsNone(result)

    def test_read_operon_negative_start_returns_none(self) -> None:
        contract = QuatBridgeContract.default()
        mem = QuatMemory(size=256, contract=contract, rng=random.Random(42), sigma_fraction=0.0)
        self.assertIsNone(mem.read_operon(-1))


class TestQuatStoreIndexSafety(unittest.TestCase):
    """QuatStore.read_operon returns None for invalid indices."""

    def test_out_of_range_index_returns_none(self) -> None:
        store = QuatStore()
        p = make_promoter(role=3, payload_len=2, shape_a=2, shape_b=0)
        operon = Operon.create(p, (1, 2))
        store.write_operon((0, 0, 0, 0), operon)
        # Only 1 operon stored, index 5 is out of range
        self.assertIsNone(store.read_operon((0, 0, 0, 0), 5))

    def test_missing_genome_returns_none(self) -> None:
        store = QuatStore()
        self.assertIsNone(store.read_operon((1, 1, 1, 1)))


if __name__ == "__main__":
    unittest.main()
