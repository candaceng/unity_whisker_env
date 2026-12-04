using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEngine;

public partial class ControlledSpatialDataset
{
    // Pose-batched version of the validated pilot. Every scene is evaluated with
    // all its spheres present. No contact approximation or new reducer is used.
    IEnumerator CaptureMultiSphereProduction()
    {
        string plan=Environment.GetEnvironmentVariable("MULTISPHERE_PRODUCTION_PLAN");
        string reference=Path.Combine("Data","PretrainingConditionedExpandedBox3D_2p5px_200k","blank.png");
        if(!File.ReadAllBytes(reference).SequenceEqual(File.ReadAllBytes(Path.Combine(root,"blank.png"))))throw new Exception("Reference blank mismatch");
        File.Copy(plan,Path.Combine(root,"objects_plan.csv"));
        var balls=new List<GameObject>{sphere};var material=sphere.GetComponent<Renderer>().sharedMaterial;
        for(int j=1;j<5;j++){CreateSphere();sphere.GetComponent<Renderer>().sharedMaterial=material;balls.Add(sphere);}
        foreach(var b in balls){b.transform.localScale=Vector3.one*2.5f;b.SetActive(false);if(b.GetComponent<Rigidbody>()!=null)throw new Exception("Unexpected sphere Rigidbody");}
        var ws=wm.whiskerNames.Select(n=>{wm.TryGetWhisker(n,out var w);return w;}).ToArray();
        var ids=new Dictionary<string,List<string>>();var batches=new Dictionary<string,int>();
        using(var meta=new StreamWriter(Path.Combine(root,"trials.csv")))
        using(var objects=new StreamWriter(Path.Combine(root,"objects.csv")))
        using(var profiles=new StreamWriter(Path.Combine(root,"contacts_by_whisker.csv")))
        using(var reader=File.ReadLines(plan).Skip(1).Where(x=>x.Length>0).Select(x=>x.Split(',')).GetEnumerator())
        {
            meta.WriteLine("trial_id,split,split_index,object_count,anchor_cell,seed,proposal_attempts,contact_rows,changed_gray_pixels,no_contact_control,insufficient_visibility_control,max_position_drift");
            objects.WriteLine("trial_id,object_index,world_x,world_y,world_z,pixel_x,pixel_y,camera_depth,estimated_diameter_px,behind_camera_control,estimated_size_valid");
            profiles.WriteLine("trial_id,"+string.Join(",",wm.whiskerNames.Select(n=>n+"_frames")));
            bool more=reader.MoveNext();int complete=0;
            while(more)
            {
                string split=reader.Current[1];if(!ids.ContainsKey(split)){ids[split]=new List<string>();batches[split]=0;}
                var chunk=new List<string[][]>();
                while(more && reader.Current[1]==split && chunk.Count<1000)
                {
                    string tid=reader.Current[0];var group=new List<string[]>();
                    do{group.Add(reader.Current);more=reader.MoveNext();}while(more && reader.Current[0]==tid);
                    chunk.Add(group.ToArray());
                }
                int n=chunk.Count;string batch=Path.Combine(root,split,"batch_"+batches[split]++);Directory.CreateDirectory(batch);
                var positions=new Vector3[n][];var signal=new float[n][];var paths=new string[n];var drifts=new float[n];
                for(int i=0;i<n;i++)
                {
                    var vv=chunk[i];if(vv.Length<1 || vv.Length>5 || vv.Length!=int.Parse(vv[0][13]))throw new Exception("Count mismatch");
                    positions[i]=vv.Select(v=>head.TransformPoint(new Vector3(float.Parse(v[9],ci),float.Parse(v[10],ci),float.Parse(v[11],ci)))).ToArray();
                    for(int j=0;j<vv.Length;j++)for(int k=0;k<j;k++)if(Vector3.Distance(positions[i][j],positions[i][k])<2.5f)throw new Exception("Interpenetration");
                    signal[i]=new float[1530];paths[i]=Path.Combine(batch,"trial_"+vv[0][0]);Directory.CreateDirectory(paths[i]);
                }
                int previous=-1;
                for(int f=0;f<51;f++)
                {
                    wm.SetAllWhiskersToFrame(f);Physics.SyncTransforms();
                    for(int i=0;i<n;i++)
                    {
                        if(previous>=0)for(int j=0;j<positions[previous].Length;j++)drifts[previous]=Mathf.Max(drifts[previous],Vector3.Distance(balls[j].transform.position,positions[previous][j]));
                        for(int j=0;j<5;j++){balls[j].SetActive(j<positions[i].Length);if(j<positions[i].Length)balls[j].transform.position=positions[i][j];}
                        Physics.SyncTransforms();foreach(var w in ws)w.ResetContactInfo();wm.EvaluateContactsAgainstStimuli();
                        for(int w=0;w<30;w++)signal[i][f*30+w]=ws[w].HasContact()?ws[w].SContact:0;
                        if(f==35 && !rec.CaptureRightEyeImage(Path.Combine(paths[i],VideoWhiskerRecorder.RightImageFileName)))throw new Exception("Render failed");
                        previous=i;
                    }
                    yield return null;
                }
                for(int j=0;j<positions[previous].Length;j++)drifts[previous]=Mathf.Max(drifts[previous],Vector3.Distance(balls[j].transform.position,positions[previous][j]));
                for(int i=0;i<n;i++)
                {
                    if(drifts[i]>1e-6f)throw new Exception("Unexpected sphere movement");
                    int[] frames=new int[30];
                    using(var writer=new StreamWriter(Path.Combine(paths[i],"whiskers.csv")))
                        for(int k=0;k<1530;k++){string s=signal[i][k].ToString("F4",ci);writer.WriteLine(s+","+(k/30-10f).ToString("F4",ci));if(float.Parse(s,ci)>0)frames[k%30]++;}
                    var vv=chunk[i];var v=vv[0];int changed=ChangedPixels(ReadPixels(Path.Combine(paths[i],VideoWhiskerRecorder.RightImageFileName)));
                    meta.WriteLine(string.Join(",",new[]{v[0],split,v[2],vv.Length.ToString(),v[4],v[5],v[14],frames.Sum().ToString(),changed.ToString(),frames.Sum()==0?"1":"0",changed<3?"1":"0",F(drifts[i])}));
                    profiles.WriteLine(v[0]+","+string.Join(",",frames));ids[split].Add(v[0]);
                    for(int j=0;j<vv.Length;j++){var p=positions[i][j];var vp=tm.rightEyeCamera.WorldToViewportPoint(p);objects.WriteLine(string.Join(",",new[]{v[0],j.ToString(),F(p.x),F(p.y),F(p.z),F(vp.x*64),F(vp.y*64),F(vp.z),vp.z>0?F(13.254833996f*2.5f/vp.z):"",vp.z<=0?"1":"0",vp.z>0?"1":"0"}));}
                }
                meta.Flush();objects.Flush();profiles.Flush();Archive(batch,n);complete+=n;
                Debug.Log("[MultiSphereProduction] captured="+complete+" split="+split);
                yield return null;
            }
        }
        foreach(var pair in ids)File.WriteAllLines(Path.Combine(root,pair.Key+"_ids.txt"),pair.Value);
        File.WriteAllText(Path.Combine(root,"dataset_complete.txt"),"All approved geometric scenes retained, including labelled sensory controls.\n"+string.Join("\n",ids.Select(p=>p.Key+"="+p.Value.Count)));
    }
}
