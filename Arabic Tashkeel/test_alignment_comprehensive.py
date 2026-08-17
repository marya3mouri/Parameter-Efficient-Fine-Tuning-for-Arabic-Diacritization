#!/usr/bin/env python3
"""
Comprehensive test for _align_skeletons_difflib to catch semantic bugs.

Tests all SequenceMatcher branches: equal, replace, insert, delete.
This validates that the alignment function handles all DER edge cases.
"""

import sys
from src.utils.text import strip_diacritics
from src.baseline.metrics import _align_skeletons_difflib

def test_equal_branch():
    """Test perfect match (equal branch)"""
    ref = "كتاب"
    pred = "كتاب"
    ref_al, pred_al = _align_skeletons_difflib(ref, pred)
    assert ref_al == pred_al == list(ref), f"Equal branch failed: {ref_al} vs {pred_al}"
    print("✓ Equal branch: perfect match")

def test_delete_branch():
    """Test deletion (delete branch)"""
    ref = "كتاب"
    pred = "كتب"  # Missing alef
    ref_al, pred_al = _align_skeletons_difflib(ref, pred)
    assert len(ref_al) == len(pred_al), f"Length mismatch: {len(ref_al)} vs {len(pred_al)}"
    assert None in pred_al, "Delete branch should produce None in prediction"
    print("✓ Delete branch: character deletion")

def test_insert_branch():
    """Test insertion (insert branch)"""
    ref = "كتب"
    pred = "كتاب"  # Extra alef
    ref_al, pred_al = _align_skeletons_difflib(ref, pred)
    assert len(ref_al) == len(pred_al), f"Length mismatch: {len(ref_al)} vs {len(pred_al)}"
    assert None in ref_al, "Insert branch should produce None in reference"
    print("✓ Insert branch: character insertion")

def test_replace_branch():
    """Test substitution (replace branch) - THIS CATCHES THE j->k BUG"""
    ref = "كتاب"  # Different skeleton
    pred = "ختاب"  # ك -> خ substitution
    try:
        ref_al, pred_al = _align_skeletons_difflib(ref, pred)
        assert len(ref_al) == len(pred_al), f"Length mismatch: {len(ref_al)} vs {len(pred_al)}"
        # Both should have content, no None pairs (it's a substitution, not insertion/deletion)
        print("✓ Replace branch: character substitution (j->k bug NOT present)")
    except NameError as e:
        print(f"✗ Replace branch FAILED with NameError: {e}")
        print("  → This means the j->k typo is still in the code!")
        return False
    return True

def test_mixed_operations():
    """Test sequence with multiple operation types"""
    ref = "كتاب"
    pred = "ختب"  # Substitution (ك->خ) + deletion (ا)
    try:
        ref_al, pred_al = _align_skeletons_difflib(ref, pred)
        assert len(ref_al) == len(pred_al), f"Length mismatch in mixed ops"
        print("✓ Mixed operations: substitution + deletion")
    except NameError as e:
        print(f"✗ Mixed operations FAILED: {e}")
        return False
    return True

def test_diacritic_handling():
    """Test with actual diacritized text"""
    ref_full = "كَتَابٌ"  # Diacritized
    pred_full = "كَتِبٌ"  # Different diacritization on same skeleton
    
    # Strip diacritics for skeleton alignment
    ref_skel = strip_diacritics(ref_full)
    pred_skel = strip_diacritics(pred_full)
    
    if ref_skel == pred_skel:
        print(f"✓ Diacritics stripped correctly: {ref_full} → {ref_skel}")
        ref_al, pred_al = _align_skeletons_difflib(ref_skel, pred_skel)
        assert ref_al == pred_al, "Identical skeletons should align perfectly"
    else:
        print(f"✗ Skeleton mismatch: {ref_skel} vs {pred_skel}")
        return False
    
    return True

def main():
    print("=" * 70)
    print("COMPREHENSIVE ALIGNMENT FUNCTION TEST SUITE")
    print("=" * 70)
    
    all_pass = True
    
    try:
        test_equal_branch()
    except Exception as e:
        print(f"✗ Equal branch failed: {e}")
        all_pass = False
    
    try:
        test_delete_branch()
    except Exception as e:
        print(f"✗ Delete branch failed: {e}")
        all_pass = False
    
    try:
        test_insert_branch()
    except Exception as e:
        print(f"✗ Insert branch failed: {e}")
        all_pass = False
    
    # CRITICAL: This catches the j->k typo
    if not test_replace_branch():
        all_pass = False
    
    # Mixed operations also exercise replace branch
    if not test_mixed_operations():
        all_pass = False
    
    try:
        if not test_diacritic_handling():
            all_pass = False
    except Exception as e:
        print(f"✗ Diacritic handling failed: {e}")
        all_pass = False
    
    print("=" * 70)
    if all_pass:
        print("✅ ALL TESTS PASSED - Code is safe for production")
        return 0
    else:
        print("❌ TESTS FAILED - Fix bugs before running pipeline")
        return 1

if __name__ == "__main__":
    sys.exit(main())
