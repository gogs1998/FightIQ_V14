"""
FightIQ V14 - Risk Management System
Institutional-grade bankroll and position risk management
"""

import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
import yaml

class RiskManager:
    """
    Comprehensive risk management for UFC betting
    Features:
    - Fractional Kelly sizing
    - Drawdown limits
    - Stop-loss rules
    - Position sizing limits
    """

    def __init__(self, config_path=None):
        # Load configuration
        if config_path is None:
            config_path = Path(__file__).parent.parent / 'config' / 'risk_limits_v14.yaml'

        with open(config_path) as f:
            config = yaml.safe_load(f)

        # Position sizing limits
        self.max_position_size = config.get('max_position_size', 0.05)
        self.min_bet_size = config.get('min_bet_size', 0.10)

        # Kelly parameters
        self.base_kelly_fraction = config.get('kelly_fraction', 0.125)
        self.kelly_multiplier = 1.0  # Dynamic adjustment

        # Drawdown limits
        self.max_daily_loss = config.get('max_daily_loss', 0.10)
        self.max_total_drawdown = config.get('max_total_drawdown', 0.25)

        # Stop-loss rules
        self.consecutive_loss_limit = config.get('consecutive_losses', 3)
        self.pause_after_losses = config.get('pause_after_losses', True)

        # State tracking
        self.bankroll_history = []
        self.peak_bankroll = None
        self.consecutive_losses = 0
        self.daily_pnl = {}
        self.is_paused = False

        print(f"✓ Risk Manager initialized")
        print(f"  Kelly Fraction: {self.base_kelly_fraction}")
        print(f"  Max Position: {self.max_position_size:.1%}")
        print(f"  Max Drawdown: {self.max_total_drawdown:.1%}")

    def calculate_position_size(self, bankroll, edge, odds, confidence=1.0):
        """
        Calculate optimal bet size using fractional Kelly

        Args:
            bankroll: Current bankroll
            edge: Expected edge (my_prob - implied_prob)
            odds: Decimal odds
            confidence: Confidence multiplier (0-1) from intervals

        Returns:
            Bet size in dollars
        """
        if self.is_paused:
            return 0.0

        # Kelly formula: edge / (odds - 1)
        if odds <= 1.0 or edge <= 0:
            return 0.0

        kelly_fraction = edge / (odds - 1)

        # Apply fractional Kelly with confidence adjustment
        adjusted_kelly = kelly_fraction * self.base_kelly_fraction * self.kelly_multiplier * confidence

        # Calculate stake
        stake = bankroll * adjusted_kelly

        # Apply limits
        stake = min(stake, bankroll * self.max_position_size)
        stake = max(stake, 0)

        # Minimum bet filter
        if stake < self.min_bet_size:
            return 0.0

        return stake

    def update_after_bet(self, bet_result, stake, date=None):
        """
        Update risk state after bet resolves

        Args:
            bet_result: 'win' or 'loss'
            stake: Amount wagered
            date: Bet date (for daily tracking)
        """
        if date is None:
            date = datetime.now().date()

        # Update consecutive losses
        if bet_result == 'loss':
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0

        # Check stop-loss trigger
        if self.consecutive_losses >= self.consecutive_loss_limit and self.pause_after_losses:
            self.is_paused = True
            print(f"\n⚠️  TRADING PAUSED: {self.consecutive_losses} consecutive losses")

        # Track daily P&L
        if date not in self.daily_pnl:
            self.daily_pnl[date] = 0.0

        pnl = stake if bet_result == 'win' else -stake
        self.daily_pnl[date] += pnl

    def update_bankroll(self, new_bankroll):
        """Update bankroll and check drawdown limits"""
        self.bankroll_history.append(new_bankroll)

        # Update peak
        if self.peak_bankroll is None or new_bankroll > self.peak_bankroll:
            self.peak_bankroll = new_bankroll

        # Calculate drawdown
        if self.peak_bankroll > 0:
            current_dd = (self.peak_bankroll - new_bankroll) / self.peak_bankroll

            # Check drawdown limit
            if current_dd > self.max_total_drawdown:
                self.is_paused = True
                print(f"\n⚠️  TRADING PAUSED: Drawdown {current_dd:.1%} exceeds limit")

                # Reduce Kelly multiplier
                self.kelly_multiplier = max(0.5, self.kelly_multiplier * 0.75)
                print(f"   Kelly multiplier reduced to {self.kelly_multiplier:.2f}")

    def get_metrics(self):
        """Return current risk metrics"""
        if not self.bankroll_history:
            return {}

        current = self.bankroll_history[-1]
        dd = (self.peak_bankroll - current) / self.peak_bankroll if self.peak_bankroll else 0

        return {
            'current_bankroll': current,
            'peak_bankroll': self.peak_bankroll,
            'drawdown': dd,
            'consecutive_losses': self.consecutive_losses,
            'kelly_multiplier': self.kelly_multiplier,
            'is_paused': self.is_paused
        }

    def reset_pause(self):
        """Manually reset trading pause"""
        self.is_paused = False
        self.consecutive_losses = 0
        print("✓ Trading resumed")


def test_risk_manager():
    """Test risk management system"""
    print("="*60)
    print("Risk Manager - Test")
    print("="*60)

    rm = RiskManager()

    # Test position sizing
    bankroll = 1000
    edge = 0.05
    odds = 2.0

    stake = rm.calculate_position_size(bankroll, edge, odds, confidence=0.9)
    print(f"\nPosition Size Calculation:")
    print(f"  Bankroll: ${bankroll}")
    print(f"  Edge: {edge:.1%}")
    print(f"  Odds: {odds}")
    print(f"  Recommended Stake: ${stake:.2f} ({stake/bankroll:.1%} of bankroll)")

    # Test drawdown tracking
    rm.update_bankroll(1000)
    rm.update_bankroll(950)
    rm.update_bankroll(900)

    metrics = rm.get_metrics()
    print(f"\nRisk Metrics:")
    print(f"  Current Bankroll: ${metrics['current_bankroll']:.2f}")
    print(f"  Peak Bankroll: ${metrics['peak_bankroll']:.2f}")
    print(f"  Drawdown: {metrics['drawdown']:.1%}")
    print(f"  Trading Status: {'PAUSED' if metrics['is_paused'] else 'ACTIVE'}")

if __name__ == "__main__":
    test_risk_manager()
