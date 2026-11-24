from crystalrep.data.text import ELEMENT_TOKEN, FORMULA_TOKEN, clean_text, mask_chemistry


def test_clean_numpy_repr():
    t = "sheets oriented in the (np.int64(0), np.int64(0), np.int64(1)) direction, np.float64(2.5)"
    assert clean_text(t) == "sheets oriented in the (0, 0, 1) direction, 2.5"
    assert clean_text(clean_text(t)) == clean_text(t)


def test_masks_formulas_and_charges():
    t = "Li6PS5Cl crystallizes in the cubic F-43m space group. Li(1+) is bonded to three S(2-) atoms."
    m = mask_chemistry(t)
    assert "Li6PS5Cl" not in m and "Li(1+)" not in m and "S(2-)" not in m
    assert m.count(FORMULA_TOKEN) == 3
    assert "cubic F-43m space group" in m  # structural content preserved


def test_space_groups_survive():
    for sg in ("P6_3/mmc", "I4/mmm", "Fm-3m", "C2/m", "P2_1/c"):
        t = f"NaCl crystallizes in the cubic {sg} space group."
        assert mask_chemistry(t) == f"{FORMULA_TOKEN} crystallizes in the cubic {sg} space group."


def test_masks_polyhedra_and_names():
    m = mask_chemistry("LiS4 tetrahedra share corners. Oxygen sits on the 4d site.")
    assert FORMULA_TOKEN in m and ELEMENT_TOKEN in m
    assert "tetrahedra share corners" in m and "4d site" in m


def test_does_not_mask_ordinary_words():
    t = "In this structure, As noted, there are No distortions."
    assert mask_chemistry(t) == t


def test_masks_bare_symbols_and_bonds():
    t = "Na is bonded to six equivalent Cl atoms. All Na-Cl bond lengths are 2.82 Å. In is bonded to I atoms."
    m = mask_chemistry(t)
    for sym in ("Na", "Cl", " In ", " I "):
        assert sym not in m, (sym, m)
    assert m.startswith(ELEMENT_TOKEN + " is bonded to six equivalent " + ELEMENT_TOKEN + " atoms")
    assert "2.82 Å" in m


def test_mask_prototype_variants():
    from crystalrep.data.text import PROTOTYPE_TOKEN, mask_prototype

    for t in [
        "[FORMULA] is Molybdenite structured and crystallizes in the hexagonal P6_3/mmc space group.",
        "[FORMULA] is Halite, Rock Salt structured and crystallizes in the cubic Fm-3m space group.",
        "[FORMULA] is Spinel-like structured and crystallizes in the cubic Fd-3m space group.",
        "[FORMULA] is beta Vanadium nitride-derived structured and crystallizes in ...",
    ]:
        m = mask_prototype(t)
        assert m.startswith(f"[FORMULA] is {PROTOTYPE_TOKEN} structured"), m
    plain = "[FORMULA] crystallizes in the cubic Fm-3m space group."
    assert mask_prototype(plain) == plain


def test_make_variant_cleans_and_masks():
    from crystalrep.data.text import make_variant

    rec = {
        "text": "NaCl is Halite structured. Oriented (np.int64(0), np.int64(0), np.int64(1)).",
        "text_masked": "[FORMULA] is Halite structured. Oriented (np.int64(0), np.int64(0), np.int64(1)).",
    }
    assert "np.int64" not in make_variant(rec, "full")
    assert make_variant(rec, "masked").startswith("[FORMULA] is Halite")
    assert "Halite" not in make_variant(rec, "masked_proto")


def test_mask_numbers_keeps_topology():
    from crystalrep.data.text import NUMBER_TOKEN, make_variant, mask_numbers

    t = "[ELEMENT] is bonded in a 6-coordinate geometry. Bond lengths range from 2.01-2.45 Å. Tilt angles are 45°. Oriented (0, 0, 1)."
    m = mask_numbers(t)
    assert "2.01" not in m and "2.45" not in m and "45°" not in m
    assert m.count(NUMBER_TOKEN) == 3
    assert "6-coordinate" in m and "(0, 0, 1)" in m
    rec = {"text": "x", "text_masked": "[FORMULA] is Halite structured. Lengths are 2.82 Å."}
    v = make_variant(rec, "masked_proto_num")
    assert "Halite" not in v and "2.82" not in v
