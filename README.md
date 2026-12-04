# Whisker capture environment

Unity **6000.0.35f1** capture code for paired visual and tactile sphere datasets, including
nominal 1D, 2D, 3D and expanded-box sampling designs.

![Mouse head, whisker array, and surrounding objects in the Unity scene](docs/images/unity-environment.png)

## Main code

| Files | Purpose |
| --- | --- |
| `Assets/Editor/ControlledSpatialLauncher.cs` | Scene loading and capture configuration |
| `Assets/Scripts/ControlledSpatialDataset.cs` | Stimulus placement, capture and archive output |
| `Assets/Scripts/MatchedGaussianBatch.cs` | Batched manifest capture, part of the same class |
| `Assets/Scripts/VideoWhiskerRecorder.cs` | Image and tactile recording |
| `Assets/Scripts/Whisker.cs`, `WhiskerManager.cs`, `WhiskerCollisionSegment.cs` | Trajectories and contact measurement |
| `Assets/Scripts/TrialManager.cs` | Camera and environment setup |

## Sampling and validation

Python scripts in `Tools/` create manifests and audit captured data:

- 1D: `prepare_matched_gaussian.py`, with `analyze_shared_contact_candidates.py`.
- 2D: `matched_gaussian_2d.py`.
- 3D: `matched_gaussian_3d.py`.
- Expanded-box variants: `trim_expanded_box.py`, `condition_expanded_box.py`.
- Conditioned 2.5-pixel extension: `extend_conditioned_2p5px.py`.
- Common audit: `audit_matched_gaussian.py`.
