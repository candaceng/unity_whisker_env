using System;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class ControlledSpatialLauncher
{
    const string Pending = "ControlledSpatial.Pending";
    public static void Run()
    {
        EditorSceneManager.OpenScene("Assets/Scenes/ShapeNetScene.unity");
        SessionState.SetBool(Pending, true);
        EditorApplication.EnterPlaymode();
    }
    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void Bootstrap()
    {
        if (!SessionState.GetBool(Pending, false)) return;
        SessionState.SetBool(Pending, false);
        foreach (var m in UnityEngine.Object.FindObjectsByType<TrialManager>(FindObjectsSortMode.None)) m.enabled = false;
        foreach (var m in UnityEngine.Object.FindObjectsByType<SweepBatchRunner>(FindObjectsSortMode.None)) m.enabled = false;
        var run = new GameObject("ControlledSpatialDataset").AddComponent<ControlledSpatialDataset>();
        run.trainCount = Int("SPATIAL_TRAIN", 1000); run.holdoutCount = Int("SPATIAL_HOLDOUT", 256);
        run.seed = Int("SPATIAL_SEED", 20261024);
        run.headLocalManifest = Environment.GetEnvironmentVariable("SPATIAL_HEAD_MANIFEST") ?? "";
        run.projectedLineManifest = Environment.GetEnvironmentVariable("SPATIAL_LINE_MANIFEST") ?? "";
        run.explicitCalibrationRepeats = Environment.GetEnvironmentVariable("SPATIAL_EXPLICIT_CALIBRATION_REPEATS") == "1";
        run.output = Environment.GetEnvironmentVariable("SPATIAL_OUTPUT") ?? "Data/ControlledSpatial_pilot";
        EditorApplication.update += Poll;
    }
    static int Int(string key, int fallback) => int.TryParse(Environment.GetEnvironmentVariable(key), out int value) ? value : fallback;
    static void Poll()
    {
        if (ControlledSpatialDataset.Failure != null) { Debug.LogError(ControlledSpatialDataset.Failure); EditorApplication.Exit(1); }
        else if (ControlledSpatialDataset.Finished) EditorApplication.Exit(0);
    }
}
