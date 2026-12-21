import pytest
from src.features import compute_legacy_erm as calculate_erm

def test_calculate_erm():
    # Test average case (50% slope, 50% delay)
    erm = calculate_erm(slope=22.5, delay=15.0)
    assert erm == pytest.approx(1.0 - (0.4 * 0.5 + 0.6 * 0.5))
    
    # Test perfect case (0 slope, 0 delay)
    erm_perfect = calculate_erm(slope=0.0, delay=0.0)
    assert erm_perfect == 1.0
    
    # Test worst case (45 slope, 30 delay)
    erm_worst = calculate_erm(slope=45.0, delay=30.0)
    assert erm_worst == 0.0
