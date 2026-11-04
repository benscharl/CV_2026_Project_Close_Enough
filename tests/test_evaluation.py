from eval_function import IMAGE_DIR, get_image_number, get_sorted_wnids, load_ground_truth


def test_ground_truth_matches_filename():
    """The file names already contain the WNID, so they must agree with the devkit labels."""
    sorted_wnids = get_sorted_wnids()
    labels = load_ground_truth()
    image_paths = sorted(IMAGE_DIR.glob("ILSVRC2012_val_*.JPEG"))[:100]
    assert len(image_paths) > 0

    for path in image_paths:
        wnid_from_name = path.stem.split("_")[3]
        label = labels[get_image_number(path) - 1]
        assert sorted_wnids[label] == wnid_from_name, path.name