using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Linq;
using UnityEngine;

// Opt-in dataset: does not change the ordinary TrialManager or recorder.
public partial class ControlledSpatialDataset : MonoBehaviour
{
    public int trainCount = 1000, holdoutCount = 256, seed = 20261024;
    public string output = "Data/ControlledSpatial_pilot";
    public float diameter = 4f, pixelStep = .025f;
    [Tooltip("Optional CSV plan: trial_id,split,split_index,pixel_x,pixel_y. Empty preserves original 2D sampler.")]
    public string projectedLineManifest = "";
    public float projectedLineDepth = 9.250076f;
    public string projectedLineBaseline = "Data/ControlledSpatial_100k";
    [Tooltip("Only for explicitly labelled determinism repeats in calibration manifests. Never permits repeated train/holdout configurations.")]
    public bool explicitCalibrationRepeats;
    public string headLocalManifest = "";
    const int BatchSize = 1000;
    readonly CultureInfo ci = CultureInfo.InvariantCulture;
    TrialManager tm;
    VideoWhiskerRecorder rec;
    WhiskerManager wm;
    Transform head;
    GameObject sphere;
    string root;
    float depth;
    Color32[] blank;
    readonly List<Vector3> contactPoints = new List<Vector3>();
    readonly List<int> contactFrames = new List<int>();

    [Serializable] class Format
    {
        public int formatVersion = 2, whiskerCount = 30, sourceFrameCount = 51;
        public string laterality = "right", tactileFile = "whiskers.csv";
        public string tactileOrdering = "frame-major, then whiskerNames order";
        public string[] tactileColumns = { "s", "theta_deg" };
        public string imageFile = "frame_right_0000.png";
        public int imageWidth = 64, imageHeight = 64, trialsPerBatch;
        public int imageCaptureSourceFrame = 35;
        public string imageProjection = "standard perspective projection";
        public Vector3 rightEyeLocalPosition;
        public float rightEyeAzimuthDegrees, rightEyeElevationDegrees, imageFieldOfViewDegrees;
        public string[] whiskerNames;
    }
    string F(float x) => x.ToString("R", ci);
    static uint Hash(uint x) { x ^= x >> 16; x *= 0x7feb352d; x ^= x >> 15; x *= 0x846ca68b; return x ^ (x >> 16); }
    static long Gcd(long a, long b) { while (b != 0) { long t = a % b; a = b; b = t; } return a; }
    public static bool Finished;
    public static string Failure;

    IEnumerator Start()
    {
        Finished = false; Failure = null;
        // Catch exceptions from the iterator so the unattended launcher reports failure.
        var run = Generate();
        while (true)
        {
            object current;
            try { if (!run.MoveNext()) break; current = run.Current; }
            catch (Exception e) { Failure = e.ToString(); Debug.LogError("[ControlledSpatial] " + e); yield break; }
            yield return current;
        }
        Finished = true;
    }

    IEnumerator Generate()
    {
        Application.runInBackground = true;
        tm = FindFirstObjectByType<TrialManager>(); rec = tm.recorder; wm = tm.whiskerManager;
        while (!wm.IsReady && !wm.InitializationFailed) yield return null;
        if (wm.InitializationFailed) throw new Exception("Whisker initialization failed");
        root = Path.GetFullPath(output);
        if (Directory.Exists(root)) throw new Exception("Refusing existing output: " + root);
        Directory.CreateDirectory(root);
        head = GameObject.Find("HeadOrigin").transform;
        UnityEngine.Random.InitState(seed);
        tm.PrepareCurrentVisualEnvironment(head, head.position, head.rotation);
        rec.rightEyeCamera = tm.rightEyeCamera; rec.whiskerManager = wm;
        rec.outW = rec.outH = 64; rec.frameCap = 51; wm.animate = false;
        foreach (var s in FindObjectsByType<ArcStimulusSpawner>(FindObjectsSortMode.None)) s.SetAllActive(false);
        foreach (var s in GameObject.FindGameObjectsWithTag("Stimulus")) s.SetActive(false);
        foreach (var w in FindObjectsByType<Whisker>(FindObjectsSortMode.None)) { w.eyeCamera = tm.rightEyeCamera; w.targetPixelHeight = 64; }
        wm.SetAllWhiskersToFrame(35); Physics.SyncTransforms();
        if (!rec.CaptureRightEyeImage(Path.Combine(root, "blank.png"))) throw new Exception("Blank render failed");
        blank = ReadPixels(Path.Combine(root, "blank.png"));

        if (!string.IsNullOrEmpty(Environment.GetEnvironmentVariable("MULTISPHERE_PRODUCTION_PLAN")))
        {
            CreateSphere();
            var production = CaptureMultiSphereProduction();
            while (production.MoveNext()) yield return production.Current;
            yield break;
        }

        if (!string.IsNullOrEmpty(Environment.GetEnvironmentVariable("MULTISPHERE_PLAN")))
        {
            CreateSphere();
            var multi = CaptureMultiSpherePilot();
            while (multi.MoveNext()) yield return multi.Current;
            yield break;
        }

        if (!string.IsNullOrEmpty(headLocalManifest))
        {
            CreateSphere();
            var capture = Environment.GetEnvironmentVariable("SPATIAL_BATCHED") == "1" ? CaptureHeadLocalBatched() : CaptureHeadLocalManifest();
            while (capture.MoveNext()) yield return capture.Current;
            yield break;
        }

        if (!string.IsNullOrEmpty(projectedLineManifest))
        {
            // The manifest fixes projected X/Y, while camera-axis depth is frozen.
            // Reuse the original setup, primitive, recorder and archive implementation.
            depth = projectedLineDepth;
            CreateSphere();
            var manifestRun = CaptureProjectedManifest();
            while (manifestRun.MoveNext()) yield return manifestRun.Current;
            yield break;
        }

        // Choose a fixed plane through the median depth of the central whisker lengths.
        var depths = new List<float>();
        for (int f = 0; f < 51; f++) for (int w = 0; w < 30; w++)
        {
            var curve = wm.GetWhiskerPositions(f, w);
            for (int p = 15; p < 95; p += 2)
            {
                var world = head.TransformPoint(curve[p]);
                float z = tm.rightEyeCamera.WorldToViewportPoint(world).z;
                if (z > 0) depths.Add(z);
            }
        }
        depths.Sort(); depth = depths[depths.Count / 2];
        float minX = 64, maxX = 0, minY = 64, maxY = 0;
        for (int f = 0; f < 51; f++) for (int w = 0; w < 30; w++)
        {
            var curve = wm.GetWhiskerPositions(f, w);
            for (int p = 5; p < 100; p++)
            {
                var world = head.TransformPoint(curve[p]); var v = tm.rightEyeCamera.WorldToViewportPoint(world);
                if (Mathf.Abs(v.z - depth) > diameter * .45f || v.x < .04f || v.x > .96f || v.y < .04f || v.y > .96f) continue;
                contactPoints.Add(world); contactFrames.Add(f);
                minX = Mathf.Min(minX, v.x * 64); maxX = Mathf.Max(maxX, v.x * 64);
                minY = Mathf.Min(minY, v.y * 64); maxY = Mathf.Max(maxY, v.y * 64);
            }
        }
        if (contactPoints.Count == 0) throw new Exception("No visible contact region on fixed plane");
        int x0 = Mathf.CeilToInt(minX / pixelStep), y0 = Mathf.CeilToInt(minY / pixelStep);
        int nx = Mathf.FloorToInt(maxX / pixelStep) - x0 + 1, ny = Mathf.FloorToInt(maxY / pixelStep) - y0 + 1;
        long capacity = (long)nx * ny;
        long stride = 2L * (Hash((uint)seed) % 1000000) + 1;
        while (Gcd(stride, capacity) != 1) stride += 2;
        long offset = Hash((uint)seed + 1) % capacity;
        File.WriteAllText(Path.Combine(root, "sampling.json"), "{\"version\":1,\"seed\":" + seed + ",\"diameter\":" + F(diameter) + ",\"cameraDepth\":" + F(depth) + ",\"pixelStep\":" + F(pixelStep) + ",\"gridCapacity\":" + capacity + ",\"minPixelX\":" + F(minX) + ",\"maxPixelX\":" + F(maxX) + ",\"minPixelY\":" + F(minY) + ",\"maxPixelY\":" + F(maxY) + ",\"environmentSeed\":" + seed + ",\"holdoutRule\":\"hash(half-pixel cell,seed) modulo 10 equals zero\"}");
        CreateSphere();
        int train = 0, hold = 0, rejected = 0;
        var batches = new Dictionary<string, string>();
        using (var metadata = new StreamWriter(Path.Combine(root, "trials.csv")))
        {
            metadata.WriteLine("trial_id,split,split_index,configuration_key,shape,diameter,head_x,head_y,head_z,world_x,world_y,world_z,pixel_x,pixel_y,camera_depth,environment_seed,contact_rows,changed_gray_pixels");
            for (long candidate = 0; candidate < capacity && (train < trainCount || hold < holdoutCount); candidate++)
            {
                long cell = (offset + candidate * stride) % capacity;
                int ix = x0 + (int)(cell % nx), iy = y0 + (int)(cell / nx);
                float px = ix * pixelStep, py = iy * pixelStep;
                uint partition = Hash((uint)Mathf.FloorToInt(px * 2) * 73856093u ^ (uint)Mathf.FloorToInt(py * 2) * 19349663u ^ (uint)seed);
                bool isHold = partition % 10 == 0;
                if (isHold ? hold >= holdoutCount : train >= trainCount) continue;
                Vector3 world = tm.rightEyeCamera.ViewportToWorldPoint(new Vector3(px / 64, py / 64, depth));
                Vector3 local = head.InverseTransformPoint(world);
                if (local.x < diameter * .5f || local.magnitude < 5 + diameter * .5f) continue;
                int best = -1; float bestD = diameter * diameter * .24f;
                for (int i = 0; i < contactPoints.Count; i++) { float d = (contactPoints[i] - world).sqrMagnitude; if (d < bestD) { bestD = d; best = i; } }
                if (best < 0) continue;
                sphere.transform.position = world;
                rec.ResetContacts(); wm.SetAllWhiskersToFrame(contactFrames[best]); Physics.SyncTransforms(); wm.EvaluateContactsAgainstStimuli();
                bool contact = false;
                foreach (string name in wm.whiskerNames) if (wm.TryGetWhisker(name, out var whisker) && whisker.HasContact()) { contact = true; break; }
                if (!contact) { rejected++; continue; }
                string split = isHold ? "holdout" : "train";
                int index = (isHold ? hold : train) + 1;
                int id = isHold ? 1000000 + index : index;
                string batch = Path.Combine(root, split, "batch_" + ((index - 1) / BatchSize));
                Directory.CreateDirectory(batch); batches[split] = batch;
                string trial = Path.Combine(batch, "trial_" + id);
                rec.SetOutputPath(trial);
                if (!rec.StartRecording(true)) throw new Exception("Recording start failed");
                for (int f = 0; f < 51; f++) { rec.ResetContacts(); wm.SetAllWhiskersToFrame(f); Physics.SyncTransforms(); wm.EvaluateContactsAgainstStimuli(); if (!rec.CaptureFrame()) throw new Exception("Frame capture failed"); }
                rec.StopRecording();
                int changed = ChangedPixels(ReadPixels(Path.Combine(trial, VideoWhiskerRecorder.RightImageFileName)));
                int rows = File.ReadLines(Path.Combine(trial, "whiskers.csv")).Count(line => float.Parse(line.Split(',')[0], ci) > 0);
                if (changed < 3 || rows == 0) { Directory.Delete(trial, true); rejected++; continue; }
                if (isHold) hold++; else train++;
                metadata.WriteLine(string.Join(",", new[] { id.ToString(), split, index.ToString(), ix + "_" + iy, "sphere", F(diameter), F(local.x), F(local.y), F(local.z), F(world.x), F(world.y), F(world.z), F(px), F(py), F(depth), seed.ToString(), rows.ToString(), changed.ToString() }));
                metadata.Flush();
                if (index % BatchSize == 0) Archive(batch, BatchSize);
                if ((train + hold) % 100 == 0) Debug.Log($"[ControlledSpatial] train={train}/{trainCount}, holdout={hold}/{holdoutCount}, rejected={rejected}, candidate={candidate}/{capacity}");
                yield return null;
            }
        }
        foreach (var entry in batches) if (Directory.Exists(entry.Value)) Archive(entry.Value, Directory.GetDirectories(entry.Value, "trial_*").Length);
        foreach (int n in new[] { 1000, 5000, 10000, 25000, 50000, 100000 })
            if (train >= n) File.WriteAllLines(Path.Combine(root, "train_" + n + ".txt"), Enumerable.Range(1, n).Select(i => i.ToString()));
        File.WriteAllText(Path.Combine(root, "generation_summary.json"), $"{{\"train\":{train},\"holdout\":{hold},\"rejected\":{rejected},\"requestedTrain\":{trainCount},\"requestedHoldout\":{holdoutCount}}}");
        if (train != trainCount || hold != holdoutCount) throw new Exception("Feasible grid exhausted; inspect capacity report before increasing density");
        File.WriteAllText(Path.Combine(root, "dataset_complete.txt"), $"train={train}\nholdout={hold}\nseed={seed}\n");
        Debug.Log("[ControlledSpatial] COMPLETE " + root);
    }

    void CreateSphere()
    {
        sphere = GameObject.CreatePrimitive(PrimitiveType.Sphere);
        sphere.name = "ControlledSphere"; sphere.tag = "Stimulus";
        sphere.layer = LayerMask.NameToLayer("Stimulus"); sphere.transform.localScale = Vector3.one * diameter;
        var material = new Material(Shader.Find("Universal Render Pipeline/Lit")); material.color = Color.gray;
        sphere.GetComponent<Renderer>().sharedMaterial = material;
    }

    [Serializable] class LineSettings
    {
        public string mode = "projected-manifest", sourceDataset, plan;
        public int seed, expectedTrain, expectedHoldout;
        public bool explicitCalibrationRepeats;
        public float diameter, cameraDepth;
        public string positionMapping = "Stable camera-space inverse of frozen perspective projection; camera-axis depth fixed. Original replay fixtures use original native helper.";
        public string duplicatePolicy = "Unique actual float32 world positions; all observation duplicates retained";
        public string controlPolicy = "No-contact or insufficient-visibility planned data retained as separate controls";
        public string[] whiskerNames;
    }

    string WorldKey(Vector3 world) => F(world.x) + "|" + F(world.y) + "|" + F(world.z);

    Vector3 ProjectedPosition(float px, float py, bool replay)
    {
        if (replay) return tm.rightEyeCamera.ViewportToWorldPoint(new Vector3(px / 64f, py / 64f, depth));
        // Native ViewportToWorldPoint aliases some subpixel heights. Solve the
        // same frozen perspective plane directly, with no change to geometry.
        var projection = tm.rightEyeCamera.projectionMatrix;
        if (Mathf.Abs(projection.m02) > 1e-7f || Mathf.Abs(projection.m12) > 1e-7f)
            throw new Exception("Unexpected off-axis projection in original camera");
        float cameraX = (float)(((double)px / 32.0 - 1.0) * depth / projection.m00);
        float cameraY = (float)(((double)py / 32.0 - 1.0) * depth / projection.m11);
        return tm.rightEyeCamera.transform.TransformPoint(new Vector3(cameraX, cameraY, depth));
    }

    IEnumerator CaptureProjectedManifest()
    {
        if (seed != 20261024 || diameter != 4f || Mathf.Abs(depth - 9.250076f) > 0.000001f)
            throw new Exception("Projected-line experiment must preserve original seed, diameter and depth");
        var originalBlank = ReadPixels(Path.Combine(projectedLineBaseline, "blank.png"));
        if (originalBlank.Length != blank.Length || !originalBlank.SequenceEqual(blank))
            throw new Exception("Blank scene differs from the original restricted dataset; refusing changed appearance/camera/environment");
        // Reference camera settings are fixed by the original paired archive.
        if ((tm.rightEyeLocalPosition - new Vector3(7.2068f, 5.5667f, -14.3873f)).sqrMagnitude > 1e-10f ||
            tm.rightEyeFieldOfViewDegrees != 135f || tm.rightEyeAzimuthDegrees != 42.5f || tm.rightEyeElevationDegrees != 22f)
            throw new Exception("Camera differs from original restricted dataset");
        File.Copy(projectedLineManifest, Path.Combine(root, "requested_trials.csv"));
        var lineSettings = new LineSettings {
            sourceDataset = Path.GetFullPath(projectedLineBaseline), plan = Path.GetFullPath(projectedLineManifest),
            seed = seed, expectedTrain = trainCount, expectedHoldout = holdoutCount, diameter = diameter, cameraDepth = depth,
            explicitCalibrationRepeats = explicitCalibrationRepeats, whiskerNames = wm.whiskerNames.ToArray() };
        if (explicitCalibrationRepeats) lineSettings.duplicatePolicy = "Explicitly labelled calibration repeats permitted; not independent samples. Train/holdout configurations remain unique.";
        File.WriteAllText(Path.Combine(root, "settings.json"), JsonUtility.ToJson(lineSettings, true));
        var originalTrain = new HashSet<string>(); var originalHoldout = new HashSet<string>();
        foreach (string line in File.ReadLines(Path.Combine(projectedLineBaseline, "trials.csv")).Skip(1))
        {
            var values = line.Split(',');
            var key = WorldKey(new Vector3(float.Parse(values[9], ci), float.Parse(values[10], ci), float.Parse(values[11], ci)));
            (values[1] == "train" ? originalTrain : originalHoldout).Add(key);
        }
        var seen = new HashSet<string>(); var seenIds = new HashSet<int>();
        // Establish actual Unity float32 configuration capacity and cross-dataset
        // exclusions before spending time recording the production manifest.
        foreach (string planned in File.ReadLines(projectedLineManifest).Skip(1))
        {
            if (string.IsNullOrWhiteSpace(planned)) continue;
            var v = planned.Split(',');
            var position = ProjectedPosition(float.Parse(v[3], ci), float.Parse(v[4], ci), v[1] == "replay");
            string positionKey = WorldKey(position);
            if (!seen.Add(positionKey) && !(explicitCalibrationRepeats && v[1] == "calibration")) throw new Exception("Planned configurations collapse at Unity float32 precision: id=" + v[0] + ", pixel_y=" + v[4] + ", position=" + positionKey);
            if (!seenIds.Add(int.Parse(v[0], ci))) throw new Exception("Duplicate planned trial ID: " + v[0]);
            if (v[1] == "holdout" && originalTrain.Contains(positionKey)) throw new Exception("Planned holdout overlaps original training");
            if (v[1] == "train" && originalHoldout.Contains(positionKey)) throw new Exception("Planned training overlaps original holdout");
        }
        Debug.Log($"[ControlledSpatial] PROJECTED_PLAN_PREFLIGHT_VALID: {seen.Count} unique actual configurations, {seenIds.Count} captures; original train/holdout exclusions passed");
        seen.Clear(); seenIds.Clear();
        var counts = new Dictionary<string, int>(); var batches = new Dictionary<string, string>();
        var trainingIds = new List<int>(); var holdoutIds = new List<int>();
        int b = wm.whiskerNames.IndexOf("RB2"), c = wm.whiskerNames.IndexOf("RC2");
        if (b < 0 || c < 0) throw new Exception("B2/C2 missing");
        int total = 0;
        using (var metadata = new StreamWriter(Path.Combine(root, "trials.csv")))
        using (var profiles = new StreamWriter(Path.Combine(root, "contacts_by_whisker.csv")))
        {
            metadata.WriteLine("trial_id,split,split_index,configuration_key,shape,diameter,head_x,head_y,head_z,world_x,world_y,world_z,pixel_x,pixel_y,camera_depth,environment_seed,contact_rows,changed_gray_pixels,b2_frames,c2_frames,b2_total_s,c2_total_s,other_contact_rows,planned_split,requested_pixel_x,requested_pixel_y");
            profiles.WriteLine("trial_id," + string.Join(",", wm.whiskerNames.Select(n => n + "_frames")) + "," + string.Join(",", wm.whiskerNames.Select(n => n + "_total_s")));
            foreach (string line in File.ReadLines(projectedLineManifest).Skip(1))
            {
                if (string.IsNullOrWhiteSpace(line)) continue;
                var values = line.Split(',');
                int id = int.Parse(values[0], ci);
                string plannedSplit = values[1];
                if (!new[] { "train", "holdout", "controls", "calibration", "replay" }.Contains(plannedSplit)) throw new Exception("Unknown planned split");
                float px = float.Parse(values[3], ci), py = float.Parse(values[4], ci);
                Vector3 world = ProjectedPosition(px, py, plannedSplit == "replay");
                string key = WorldKey(world);
                if (!seen.Add(key) && !(explicitCalibrationRepeats && plannedSplit == "calibration")) throw new Exception("Duplicate actual configuration: " + id);
                if (!seenIds.Add(id)) throw new Exception("Duplicate trial ID: " + id);
                if (plannedSplit == "holdout" && originalTrain.Contains(key)) throw new Exception("New holdout overlaps original restricted training");
                if (plannedSplit == "train" && originalHoldout.Contains(key)) throw new Exception("New training overlaps original restricted holdout");
                sphere.transform.position = world;
                string temporary = Path.Combine(root, "pending", "trial_" + id);
                rec.SetOutputPath(temporary);
                if (!rec.StartRecording(true)) throw new Exception("Recording failed");
                for (int f = 0; f < 51; f++)
                {
                    rec.ResetContacts(); wm.SetAllWhiskersToFrame(f); Physics.SyncTransforms(); wm.EvaluateContactsAgainstStimuli();
                    if (!rec.CaptureFrame()) throw new Exception("Incomplete capture " + id);
                }
                rec.StopRecording();
                int[] frames = new int[30]; float[] sums = new float[30]; int rowIndex = 0;
                foreach (string tactileRow in File.ReadLines(Path.Combine(temporary, VideoWhiskerRecorder.TactileFileName)))
                {
                    float s = float.Parse(tactileRow.Split(',')[0], ci);
                    if (s > 0) { frames[rowIndex % 30]++; sums[rowIndex % 30] += s; }
                    rowIndex++;
                }
                if (rowIndex != 1530) throw new Exception("Incorrect row count");
                int contacts = frames.Sum(); int changed = ChangedPixels(ReadPixels(Path.Combine(temporary, VideoWhiskerRecorder.RightImageFileName)));
                string split = plannedSplit;
                if ((split == "train" || split == "holdout") && (contacts == 0 || changed < 3)) split = "controls";
                if (!counts.ContainsKey(split)) counts[split] = 0;
                int index = ++counts[split];
                string batch = Path.Combine(root, split, "batch_" + ((index - 1) / BatchSize));
                Directory.CreateDirectory(batch); batches[split] = batch;
                Directory.Move(temporary, Path.Combine(batch, "trial_" + id));
                Vector3 local = head.InverseTransformPoint(world); var projected = tm.rightEyeCamera.WorldToViewportPoint(world);
                metadata.WriteLine(string.Join(",", new[] { id.ToString(), split, index.ToString(), key, "sphere", F(diameter), F(local.x), F(local.y), F(local.z), F(world.x), F(world.y), F(world.z), F(projected.x * 64), F(projected.y * 64), F(projected.z), seed.ToString(), contacts.ToString(), changed.ToString(), frames[b].ToString(), frames[c].ToString(), F(sums[b]), F(sums[c]), (contacts - frames[b] - frames[c]).ToString(), plannedSplit, F(px), F(py) }));
                metadata.Flush();
                profiles.WriteLine(id.ToString() + "," + string.Join(",", frames.Select(n => n.ToString())) + "," + string.Join(",", sums.Select(s => F(s))));
                profiles.Flush();
                if (split == "train") trainingIds.Add(id);
                if (split == "holdout") holdoutIds.Add(id);
                if (index % BatchSize == 0) Archive(batch, BatchSize);
                total++;
                if (total % 100 == 0) Debug.Log($"[ControlledSpatial] projected-line captured={total}, train={trainingIds.Count}/{trainCount}, holdout={holdoutIds.Count}/{holdoutCount}");
                yield return null;
            }
        }
        foreach (var entry in batches) if (Directory.Exists(entry.Value)) Archive(entry.Value, Directory.GetDirectories(entry.Value, "trial_*").Length);
        File.WriteAllLines(Path.Combine(root, "train_ids.txt"), trainingIds.Select(i => i.ToString()));
        File.WriteAllLines(Path.Combine(root, "holdout_ids.txt"), holdoutIds.Select(i => i.ToString()));
        foreach (int n in new[] { 1000, 5000, 10000, 25000, 50000, 100000 })
            if (trainingIds.Count >= n) File.WriteAllLines(Path.Combine(root, "train_" + n + ".txt"), trainingIds.Take(n).Select(i => i.ToString()));
        File.WriteAllText(Path.Combine(root, "generation_summary.json"), JsonUtility.ToJson(new LineCounts {
            sampled = total, train = trainingIds.Count, holdout = holdoutIds.Count,
            controls = counts.ContainsKey("controls") ? counts["controls"] : 0 }, true));
        if (trainingIds.Count != trainCount || holdoutIds.Count != holdoutCount)
            throw new Exception("Actual contacting train/holdout count differs from the plan; records retained for diagnosis");
        File.WriteAllText(Path.Combine(root, "dataset_complete.txt"), $"projected_line=true\ntrain={trainingIds.Count}\nholdout={holdoutIds.Count}\nsampled={total}\n");
        Debug.Log("[ControlledSpatial] PROJECTED_LINE_COMPLETE " + root);
    }

    // Opt-in matched design: retain every planned trial in its original split.
    // Manifest columns: id,split,index,class,nominal_x,nominal_y,nominal_z,x,y,z,diameter.
    IEnumerator CaptureHeadLocalManifest()
    {
        File.Copy(headLocalManifest, Path.Combine(root, "capture_plan.csv"));
        var counts = new Dictionary<string,int>(); var batches = new Dictionary<string,string>();
        var ids = new Dictionary<string,List<string>>(); var seen = new HashSet<string>();
        using (var metadata = new StreamWriter(Path.Combine(root,"trials.csv")))
        using (var profiles = new StreamWriter(Path.Combine(root,"contacts_by_whisker.csv")))
        {
            metadata.WriteLine("trial_id,split,split_index,condition,nominal_x,nominal_y,nominal_z,head_x,head_y,head_z,diameter,world_x,world_y,world_z,pixel_x,pixel_y,camera_depth,environment_seed,contact_rows,changed_gray_pixels,no_contact_control,insufficient_visibility_control");
            profiles.WriteLine("trial_id,"+string.Join(",",wm.whiskerNames.Select(n=>n+"_frames")));
            foreach (var line in File.ReadLines(headLocalManifest).Skip(1))
            {
                var v=line.Split(','); string split=v[1];
                var local=new Vector3(float.Parse(v[7],ci),float.Parse(v[8],ci),float.Parse(v[9],ci));
                diameter=float.Parse(v[10],ci); sphere.transform.localScale=Vector3.one*diameter;
                var world=head.TransformPoint(local); sphere.transform.position=world;
                if(!seen.Add(WorldKey(world)+"|"+F(diameter))) throw new Exception("Duplicate actual configuration "+v[0]);
                if(!counts.ContainsKey(split)){counts[split]=0;ids[split]=new List<string>();}
                int index=++counts[split]; ids[split].Add(v[0]);
                string batch=Path.Combine(root,split,"batch_"+((index-1)/BatchSize));
                Directory.CreateDirectory(batch); batches[split]=batch;
                string trial=Path.Combine(batch,"trial_"+v[0]);rec.SetOutputPath(trial);
                if(!rec.StartRecording(true))throw new Exception("Recording failed");
                for(int f=0;f<51;f++){rec.ResetContacts();wm.SetAllWhiskersToFrame(f);Physics.SyncTransforms();wm.EvaluateContactsAgainstStimuli();if(!rec.CaptureFrame())throw new Exception("Capture failed");}
                rec.StopRecording();
                int[] frames=new int[30];int row=0;
                foreach(var raw in File.ReadLines(Path.Combine(trial,VideoWhiskerRecorder.TactileFileName))){if(float.Parse(raw.Split(',')[0],ci)>0)frames[row%30]++;row++;}
                if(row!=1530)throw new Exception("Tactile row count");
                int changed=ChangedPixels(ReadPixels(Path.Combine(trial,VideoWhiskerRecorder.RightImageFileName)));
                var vp=tm.rightEyeCamera.WorldToViewportPoint(world);
                metadata.WriteLine(string.Join(",",v.Take(11))+","+string.Join(",",new[]{F(world.x),F(world.y),F(world.z),F(vp.x*64),F(vp.y*64),F(vp.z),seed.ToString(),frames.Sum().ToString(),changed.ToString(),(frames.Sum()==0?"1":"0"),(changed<3?"1":"0")}));metadata.Flush();
                profiles.WriteLine(v[0]+","+string.Join(",",frames));profiles.Flush();
                if(index%BatchSize==0)Archive(batch,BatchSize);
                if(counts.Values.Sum()%100==0)Debug.Log("[Matched] captured="+counts.Values.Sum());
                yield return null;
            }
        }
        foreach(var entry in batches)if(Directory.Exists(entry.Value))Archive(entry.Value,Directory.GetDirectories(entry.Value,"trial_*").Length);
        foreach(var entry in ids){File.WriteAllLines(Path.Combine(root,entry.Key+"_ids.txt"),entry.Value);if(entry.Key=="train")foreach(int n in new[]{1000,10000,100000})if(entry.Value.Count>=n)File.WriteAllLines(Path.Combine(root,"train_"+n+".txt"),entry.Value.Take(n));}
        File.WriteAllText(Path.Combine(root,"dataset_complete.txt"),"All planned trials retained; no contact or visibility rejection.\n"+string.Join("\n",counts.Select(p=>p.Key+"="+p.Value)));
    }

    [Serializable] class LineCounts { public int sampled, train, holdout, controls; }

    void Archive(string folder, int count)
    {
        var format = new Format { whiskerNames = wm.whiskerNames.ToArray(), trialsPerBatch = count,
            rightEyeLocalPosition = tm.rightEyeLocalPosition, rightEyeAzimuthDegrees = tm.rightEyeAzimuthDegrees,
            rightEyeElevationDegrees = tm.rightEyeElevationDegrees, imageFieldOfViewDegrees = tm.rightEyeFieldOfViewDegrees };
        File.WriteAllText(Path.Combine(folder, "dataset_format.json"), JsonUtility.ToJson(format, true));
        string path = folder + ".zip";
        ZipFile.CreateFromDirectory(folder, path + ".partial", System.IO.Compression.CompressionLevel.Optimal, false);
        using (var zip = ZipFile.OpenRead(path + ".partial"))
            if (zip.Entries.Count != count * 2 + 1) throw new Exception("Archive entry count mismatch");
        File.Move(path + ".partial", path);
        string resolved = Path.GetFullPath(folder);
        if (!resolved.StartsWith(root + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase)) throw new Exception("Unsafe archive cleanup path");
        Directory.Delete(resolved, true);
    }
    Color32[] ReadPixels(string path)
    {
        var texture = new Texture2D(2, 2); texture.LoadImage(File.ReadAllBytes(path));
        var result = texture.GetPixels32(); Destroy(texture); return result;
    }
    int ChangedPixels(Color32[] pixels)
    {
        int count = 0;
        for (int i = 0; i < pixels.Length; i++)
        {
            float a = .299f * pixels[i].r + .587f * pixels[i].g + .114f * pixels[i].b;
            float b = .299f * blank[i].r + .587f * blank[i].g + .114f * blank[i].b;
            if (Mathf.Abs(a - b) >= 2) count++;
        }
        return count;
    }
}
