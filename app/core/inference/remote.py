"""The simulated "cloud" side of the remote tier (ADR-1): metered price, daily quota, network delay.

`cloud_api` is a second self-hosted llama.cpp server, not a real provider. This module holds what
makes it behave like a paid endpoint, read from `gateway.pricing_file`:

    price(tokens_in, tokens_out) = max(min_charge, tokens_in/1000 * in_rate + tokens_out/1000 * out_rate)
    rtt_s(bandwidth_kbps)        = base_rtt_ms/1000 + payload_kb * 8 / bandwidth_kbps

A real provider would replace this file's numbers, not the router.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class RemotePricing:
    currency: str = "INR"
    input_per_1k: float = 0.25
    output_per_1k: float = 1.0
    min_charge: float = 0.02
    daily_limit: float = 500.0
    quota_unit: str = "requests"
    base_rtt_ms: float = 120.0
    payload_kb: float = 4.0

    @classmethod
    def from_yaml(cls, path: Path) -> RemotePricing:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        tier = data.get("remote_tier", {})
        quota = data.get("quota", {})
        net = data.get("network", {})
        d = cls()
        return cls(
            currency=data.get("currency", d.currency),
            input_per_1k=float(tier.get("input_per_1k_tokens", d.input_per_1k)),
            output_per_1k=float(tier.get("output_per_1k_tokens", d.output_per_1k)),
            min_charge=float(tier.get("min_charge_per_request", d.min_charge)),
            daily_limit=float(quota.get("daily_limit", d.daily_limit)),
            quota_unit=str(quota.get("unit", d.quota_unit)),
            base_rtt_ms=float(net.get("base_rtt_ms", d.base_rtt_ms)),
            payload_kb=float(net.get("payload_kb_per_request", d.payload_kb)),
        )

    def price(self, tokens_in: int, tokens_out: int) -> float:
        metered = tokens_in / 1000 * self.input_per_1k + tokens_out / 1000 * self.output_per_1k
        return round(max(self.min_charge, metered), 4)

    def rtt_s(self, bandwidth_kbps: float) -> float:
        return self.base_rtt_ms / 1000 + self.payload_kb * 8 / max(bandwidth_kbps, 1e-3)


def estimate_tokens(text: str) -> int:
    """Rough prompt size before tokenising (~1.3 tokens per word for English)."""
    return max(1, round(len(text.split()) * 1.3))
