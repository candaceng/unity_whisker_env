using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using UnityEngine;

public partial class ControlledSpatialDataset
{
    // Batch only the pose updates. Every sphere is still evaluated separately by
    // the unchanged Unity broad-phase/refinement code with full contact resets.
    IEnumerator CaptureHeadLocalBatched()
    {
        File.Copy(headLocalManifest,Path.Combine(root,"capture_plan.csv"));
        var planned=File.ReadLines(headLocalManifest).Skip(1).Where(s=>!string.IsNullOrWhiteSpace(s)).Select(s=>s.Split(',')).ToArray();
        var whiskers=wm.whiskerNames.Select(n=>{wm.TryGetWhisker(n,out var w);return w;}).ToArray();
        var counts=new Dictionary<string,int>();var ids=new Dictionary<string,List<string>>();var seen=new HashSet<string>();
        foreach(var v in planned)
        {
            var pos=head.TransformPoint(new Vector3(float.Parse(v[7],ci),float.Parse(v[8],ci),float.Parse(v[9],ci)));
            if(!seen.Add(WorldKey(pos)+"|"+v[10]))throw new Exception("Duplicate planned configuration "+v[0]);
        }
        using(var meta=new StreamWriter(Path.Combine(root,"trials.csv")))
        using(var profiles=new StreamWriter(Path.Combine(root,"contacts_by_whisker.csv")))
        {
            meta.WriteLine("trial_id,split,split_index,condition,nominal_x,nominal_y,nominal_z,head_x,head_y,head_z,diameter,world_x,world_y,world_z,pixel_x,pixel_y,camera_depth,environment_seed,contact_rows,changed_gray_pixels,no_contact_control,insufficient_visibility_control");
            profiles.WriteLine("trial_id,"+string.Join(",",wm.whiskerNames.Select(n=>n+"_frames")));
            // Split-homogeneous batches preserve preprocessing's batch_*.zip layout.
            foreach(var group in planned.GroupBy(v=>v[1]))
            {
                string split=group.Key;var lines=group.ToArray();counts[split]=0;ids[split]=new List<string>();
                for(int start=0;start<lines.Length;start+=BatchSize)
                {
                    var chunk=lines.Skip(start).Take(BatchSize).ToArray();int n=chunk.Length;
                    string batch=Path.Combine(root,split,"batch_"+(start/BatchSize));Directory.CreateDirectory(batch);
                    var positions=new Vector3[n];var sizes=new float[n];var signals=new float[n][];var paths=new string[n];
                    for(int i=0;i<n;i++)
                    {
                        var v=chunk[i];positions[i]=head.TransformPoint(new Vector3(float.Parse(v[7],ci),float.Parse(v[8],ci),float.Parse(v[9],ci)));
                        sizes[i]=float.Parse(v[10],ci);signals[i]=new float[3060];paths[i]=Path.Combine(batch,"trial_"+v[0]);Directory.CreateDirectory(paths[i]);
                    }
                    for(int f=0;f<51;f++)
                    {
                        wm.SetAllWhiskersToFrame(f);Physics.SyncTransforms();
                        for(int i=0;i<n;i++)
                        {
                            sphere.transform.position=positions[i];sphere.transform.localScale=Vector3.one*sizes[i];
                            foreach(var w in whiskers)w.ResetContactInfo();
                            Physics.SyncTransforms();wm.EvaluateContactsAgainstStimuli();
                            for(int w=0;w<30;w++){int k=(f*30+w)*2;signals[i][k]=whiskers[w].HasContact()?whiskers[w].SContact:0f;signals[i][k+1]=whiskers[w].thetaWDeg;}
                            if(f==VideoWhiskerRecorder.ImageCaptureSourceFrame && !rec.CaptureRightEyeImage(Path.Combine(paths[i],VideoWhiskerRecorder.RightImageFileName)))throw new Exception("Image capture failed");
                        }
                        yield return null;
                    }
                    for(int i=0;i<n;i++)
                    {
                        int[] frames=new int[30];var raw=signals[i];
                        using(var writer=new StreamWriter(Path.Combine(paths[i],VideoWhiskerRecorder.TactileFileName)))
                            for(int k=0;k<1530;k++)
                            {
                                if(float.IsNaN(raw[k*2])||float.IsInfinity(raw[k*2]))throw new Exception("Nonfinite tactile");
                                writer.Write(raw[k*2].ToString("F4",ci));writer.Write(',');writer.WriteLine(raw[k*2+1].ToString("F4",ci));
                                // Audit the stored precision, matching the ordinary path.
                                if(float.Parse(raw[k*2].ToString("F4",ci),ci)>0)frames[k%30]++;
                            }
                        var v=chunk[i];var world=positions[i];var vp=tm.rightEyeCamera.WorldToViewportPoint(world);
                        int changed=ChangedPixels(ReadPixels(Path.Combine(paths[i],VideoWhiskerRecorder.RightImageFileName)));
                        meta.WriteLine(string.Join(",",v)+","+string.Join(",",new[]{F(world.x),F(world.y),F(world.z),F(vp.x*64),F(vp.y*64),F(vp.z),seed.ToString(),frames.Sum().ToString(),changed.ToString(),frames.Sum()==0?"1":"0",changed<3?"1":"0"}));
                        profiles.WriteLine(v[0]+","+string.Join(",",frames));ids[split].Add(v[0]);counts[split]++;
                    }
                    meta.Flush();profiles.Flush();Archive(batch,n);
                    Debug.Log("[MatchedBatch] captured="+counts.Values.Sum()+" / "+planned.Length);
                    yield return null;
                }
            }
        }
        foreach(var entry in ids)
        {
            File.WriteAllLines(Path.Combine(root,entry.Key+"_ids.txt"),entry.Value);
            if(entry.Key=="train")foreach(int n in new[]{1000,10000,100000})if(entry.Value.Count>=n)File.WriteAllLines(Path.Combine(root,"train_"+n+".txt"),entry.Value.Take(n));
        }
        File.WriteAllText(Path.Combine(root,"dataset_complete.txt"),"All planned draws retained; frame-batched physical evaluation.\n"+string.Join("\n",counts.Select(p=>p.Key+"="+p.Value)));
    }
}
