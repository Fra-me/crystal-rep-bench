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
