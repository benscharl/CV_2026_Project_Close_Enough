from eval_function import IMAGE_DIR, get_image_number, get_sorted_wnids, load_ground_truth, RESULTS_DIR, top_k_correct
import numpy as np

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


def test_pytorch_accuracy_is_reasonable():
    """ResNet-50 V1 gets about 76% top-1. Much lower means the labels are probably mapped wrong."""
    data = np.load(RESULTS_DIR / "pytorch.npz")
    pred = np.argmax(data["logits"], axis=1)
    top1 = np.mean(pred == data["labels"])
    assert top1 > 0.6


def test_onnx_matches_pytorch():
    torch_data = np.load(RESULTS_DIR / "pytorch.npz")
    onnx_data = np.load(RESULTS_DIR / "onnx.npz")

    torch_pred = np.argmax(torch_data["logits"], axis=1)
    onnx_pred = np.argmax(onnx_data["logits"], axis=1)
    assert np.array_equal(torch_pred, onnx_pred)

    assert np.allclose(torch_data["logits"], onnx_data["logits"], rtol=1e-5, atol=1e-4)


def test_top_k_correct():
    logits = np.array([[0.1, 0.9, 0.0],
                       [0.8, 0.1, 0.5]])
    labels = np.array([1, 2])
    # image 0: label 1 is the best prediction
    # image 1: label 2 is only the second best
    assert list(top_k_correct(logits, labels, 1)) == [True, False]
    assert list(top_k_correct(logits, labels, 2)) == [True, True]
    
def test_compiled_baseline_matches_onnx():
    onnx_data = np.load(RESULTS_DIR / "onnx.npz")
    compiled_data = np.load(RESULTS_DIR / "baseline.npz")
    n = len(compiled_data["labels"])
    assert np.array_equal(np.argmax(onnx_data["logits"][:n], axis=1),
                          np.argmax(compiled_data["logits"], axis=1))
    assert np.allclose(onnx_data["logits"][:n], compiled_data["logits"], rtol=1e-4, atol=1e-4)