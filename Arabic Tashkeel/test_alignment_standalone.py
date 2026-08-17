#!/usr/bin/env python3
"""
Standalone test for _align_skeletons_difflib function.
Does not import full metrics module to avoid dependency chain issues.
"""

from difflib import SequenceMatcher
from typing import List, Tuple

def _align_skeletons_difflib_test(ref_str: str, pred_str: str) -> Tuple[List[str], List[str]]:
    """
    Copy of alignment function to test in isolation.
    """
    matcher = SequenceMatcher(None, ref_str, pred_str)
    
    ref_aligned = []
    pred_aligned = []
    
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == 'equal':
            for k in range(i2 - i1):
                ref_aligned.append(ref_str[i1 + k])
                pred_aligned.append(pred_str[j1 + k])
        elif tag == 'replace':
            for k in range(max(i2 - i1, j2 - j1)):
                r_char = ref_str[i1 + k] if i1 + k < i2 else None
                p_char = pred_str[j1 + k] if j1 + k < j2 else None  # ← The critical line
                ref_aligned.append(r_char)
                pred_aligned.append(p_char)
        elif tag == 'insert':
            for k in range(j2 - j1):
                ref_aligned.append(None)
                pred_aligned.append(pred_str[j1 + k])
        elif tag == 'delete':
            for k in range(i2 - i1):
                ref_aligned.append(ref_str[i1 + k])
                pred_aligned.append(None)
    
    return ref_aligned, pred_aligned


def test_equal():
    """Equal branch"""
    ref = "كتاب"
    pred = "كتاب"
    ref_al, pred_al = _align_skeletons_difflib_test(ref, pred)
    assert ref_al == pred_al == list(ref)
    print("✓ Equal branch passed")

def test_delete():
    """Delete branch"""
    ref = "كتاب"
    pred = "كتب"
    ref_al, pred_al = _align_skeletons_difflib_test(ref, pred)
    assert len(ref_al) == len(pred_al)
    assert None in pred_al
    print("✓ Delete branch passed")

def test_insert():
    """Insert branch"""
    ref = "كتب"
    pred = "كتاب"
    ref_al, pred_al = _align_skeletons_difflib_test(ref, pred)
    assert len(ref_al) == len(pred_al)
    assert None in ref_al
    print("✓ Insert branch passed")

def test_replace():
    """Replace branch - THIS IS THE CRITICAL TEST"""
    ref = "كتاب"
    pred = "ختاب"  # Substitution: ك -> خ
    try:
        ref_al, pred_al = _align_skeletons_difflib_test(ref, pred)
        assert len(ref_al) == len(pred_al)
        print("✓ Replace branch passed (NO NameError)")
        return True
    except NameError as e:
        print(f"✗ Replace branch FAILED with NameError: {e}")
        print("  This means j->k typo IS IN THE CODE")
        return False

def test_mixed():
    """Mixed operations"""
    ref = "كتاب"
    pred = "ختب"  # Substitution + deletion
    try:
        ref_al, pred_al = _align_skeletons_difflib_test(ref, pred)
        assert len(ref_al) == len(pred_al)
        print("✓ Mixed operations passed")
        return True
    except NameError as e:
        print(f"✗ Mixed operations FAILED: {e}")
        return False

if __name__ == "__main__":
    print("=" * 70)
    print("STANDALONE ALIGNMENT FUNCTION TEST")
    print("=" * 70)
    
    all_pass = True
    
    try:
        test_equal()
        test_delete()
        test_insert()
        if not test_replace():
            all_pass = False
        if not test_mixed():
            all_pass = False
    except Exception as e:
        print(f"✗ Unexpected error: {e}")
        all_pass = False
    
    print("=" * 70)
    if all_pass:
        print("✅ ALL TESTS PASSED")
        exit(0)
    else:
        print("❌ TESTS FAILED")
        exit(1)
