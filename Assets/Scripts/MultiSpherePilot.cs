using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEngine;

// Opt-in pilot only. Reuses the unchanged geometry, contact reducer and archive format.
public partial class ControlledSpatialDataset
{
    IEnumerator CaptureMultiSpherePilot()
    {
        string plan = Environment.GetEnvironmentVariable("MULTISPHERE_PLAN");
        var lines = File.ReadAllLines(plan).Skip(1).Where(x=>x.Length>0).Select(x=>x.Split(',')).ToArray();
        File.Copy(plan,Path.Combine(root,"objects_plan.csv"));
        string referenceBlank=Path.Combine("Data/PretrainingConditionedExpandedBox3D_2p5px_200k","blank.png");
        if(!File.ReadAllBytes(referenceBlank).SequenceEqual(File.ReadAllBytes(Path.Combine(root,"blank.png"))))throw new Exception("Baseline blank mismatch");
        var balls = new List<GameObject>{sphere};
        var shared = sphere.GetComponent<Renderer>().sharedMaterial;
        for(int j=1;j<5;j++)
        {
            CreateSphere(); sphere.GetComponent<Renderer>().sharedMaterial=shared; balls.Add(sphere);
        }
        foreach(var b in balls){b.name="PilotSphere_"+balls.IndexOf(b);b.transform.localScale=Vector3.one*2.5f;b.SetActive(false);if(b.GetComponent<Rigidbody>()!=null)throw new Exception("Unexpected dynamic sphere");}
        var ws=wm.whiskerNames.Select(n=>{wm.TryGetWhisker(n,out var w);return w;}).ToArray();
        var counts=new Dictionary<string,int>();var ids=new Dictionary<string,List<string>>();var batches=new Dictionary<string,string>();
        using(var meta=new StreamWriter(Path.Combine(root,"trials.csv")))
        using(var objs=new StreamWriter(Path.Combine(root,"objects.csv")))
        {
            meta.WriteLine("trial_id,split,split_index,object_count,anchor_cell,seed,contact_rows,changed_gray_pixels,no_contact_control,insufficient_visibility_control,multi_contact_rows,aggregation_mismatches,max_position_drift");
            objs.WriteLine("trial_id,object_index,isolated_contact_rows,retained_contact_rows,unique_contact_rows,isolated_changed_pixels,removal_changed_pixels,pixel_x,pixel_y,camera_depth,estimated_diameter_px");
            int completed=0;
            foreach(var group in lines.GroupBy(v=>v[0]))
            {
                var vv=group.ToArray();var v=vv[0];string split=v[1],id=v[0];int n=vv.Length;
                if(!counts.ContainsKey(split)){counts[split]=0;ids[split]=new List<string>();}
                int ix=++counts[split];ids[split].Add(id);
                string batch=Path.Combine(root,split,"batch_"+((ix-1)/100));Directory.CreateDirectory(batch);batches[split]=batch;
                string trial=Path.Combine(batch,"trial_"+id);Directory.CreateDirectory(trial);
                var positions=vv.Select(r=>head.TransformPoint(new Vector3(float.Parse(r[9],ci),float.Parse(r[10],ci),float.Parse(r[11],ci)))).ToArray();
                for(int j=0;j<5;j++){balls[j].SetActive(j<n);if(j<n)balls[j].transform.position=positions[j];}
                Physics.SyncTransforms();
                for(int j=0;j<n;j++)for(int k=0;k<j;k++)if(Vector3.Distance(positions[j],positions[k])<2.5f)throw new Exception("Sphere interpenetration");
                var full=new float[1530];var isolated=new float[n][];for(int j=0;j<n;j++)isolated[j]=new float[1530];
                for(int f=0;f<51;f++)
                {
                    wm.SetAllWhiskersToFrame(f);Physics.SyncTransforms();
                    foreach(var w in ws)w.ResetContactInfo();wm.EvaluateContactsAgainstStimuli();
                    for(int w=0;w<30;w++)full[f*30+w]=ws[w].HasContact()?ws[w].SContact:0;
                    for(int j=0;j<n;j++)
                    {
                        for(int k=0;k<n;k++)balls[k].GetComponent<Collider>().enabled=k==j;
                        Physics.SyncTransforms();foreach(var w in ws)w.ResetContactInfo();wm.EvaluateContactsAgainstStimuli();
                        for(int w=0;w<30;w++)isolated[j][f*30+w]=ws[w].HasContact()?ws[w].SContact:0;
                    }
                    for(int j=0;j<n;j++)balls[j].GetComponent<Collider>().enabled=true;
                    if(f==35)
                    {
                        if(!rec.CaptureRightEyeImage(Path.Combine(trial,VideoWhiskerRecorder.RightImageFileName)))throw new Exception("Scene render failed");
                        string diagnostic=Path.Combine(root,"diagnostics",id);Directory.CreateDirectory(diagnostic);
                        for(int j=0;j<n;j++)
                        {
                            for(int k=0;k<n;k++)balls[k].GetComponent<Renderer>().enabled=k==j;
                            if(!rec.CaptureRightEyeImage(Path.Combine(diagnostic,"isolated_"+j+".png")))throw new Exception("Isolated render failed");
                            for(int k=0;k<n;k++)balls[k].GetComponent<Renderer>().enabled=k!=j;
                            if(!rec.CaptureRightEyeImage(Path.Combine(diagnostic,"removed_"+j+".png")))throw new Exception("Removal render failed");
                        }
                        for(int j=0;j<n;j++)balls[j].GetComponent<Renderer>().enabled=true;
                    }
                }
                // Yield a real player frame, then verify no physics/animation moved a sphere.
                yield return null;
                float drift=0;for(int j=0;j<n;j++)drift=Mathf.Max(drift,Vector3.Distance(positions[j],balls[j].transform.position));
                if(drift>1e-6f)throw new Exception("Sphere moved "+id);
                int multiple=0,mismatch=0;
                for(int k=0;k<1530;k++){if(isolated.Count(a=>a[k]>0)>1)multiple++;if(Mathf.Abs(full[k]-isolated.Max(a=>a[k]))>1e-6f)mismatch++;}
                using(var writer=new StreamWriter(Path.Combine(trial,"whiskers.csv")))
                    for(int k=0;k<1530;k++)writer.WriteLine(full[k].ToString("F4",ci)+","+(k/30-10f).ToString("F4",ci));
                using(var writer=new StreamWriter(Path.Combine(root,"diagnostics",id,"isolated_contacts.csv")))
                    for(int k=0;k<1530;k++)writer.WriteLine(string.Join(",",isolated.Select(a=>a[k].ToString("R",ci))));
                var img=ReadPixels(Path.Combine(trial,VideoWhiskerRecorder.RightImageFileName));int changed=ChangedPixels(img);
                int contact=full.Count(x=>float.Parse(x.ToString("F4",ci),ci)>0);
                meta.WriteLine(string.Join(",",new[]{id,split,ix.ToString(),n.ToString(),v[4],v[5],contact.ToString(),changed.ToString(),contact==0?"1":"0",changed<3?"1":"0",multiple.ToString(),mismatch.ToString(),F(drift)}));
                for(int j=0;j<n;j++)
                {
                    int retained=0,unique=0;
                    for(int k=0;k<1530;k++)if(isolated[j][k]>0 && Mathf.Abs(full[k]-isolated[j][k])<1e-6f){retained++;if(isolated.Count(a=>Mathf.Abs(a[k]-full[k])<1e-6f)==1)unique++;}
                    string diagnostic=Path.Combine(root,"diagnostics",id);var removed=ReadPixels(Path.Combine(diagnostic,"removed_"+j+".png"));
                    int delta=0;for(int k=0;k<img.Length;k++){float a=.299f*img[k].r+.587f*img[k].g+.114f*img[k].b;float b=.299f*removed[k].r+.587f*removed[k].g+.114f*removed[k].b;if(Mathf.Abs(a-b)>=2)delta++;}
                    var vp=tm.rightEyeCamera.WorldToViewportPoint(positions[j]);
                    objs.WriteLine(string.Join(",",new[]{id,j.ToString(),isolated[j].Count(x=>x>0).ToString(),retained.ToString(),unique.ToString(),ChangedPixels(ReadPixels(Path.Combine(diagnostic,"isolated_"+j+".png"))).ToString(),delta.ToString(),F(vp.x*64),F(vp.y*64),F(vp.z),F(13.254833996f*2.5f/vp.z)}));
                }
                meta.Flush();objs.Flush();if(ix%100==0)Archive(batch,100);
                completed++;if(completed%25==0)Debug.Log("[MultiSpherePilot] "+completed+" scenes");
            }
        }
        foreach(var entry in batches)if(Directory.Exists(entry.Value))Archive(entry.Value,Directory.GetDirectories(entry.Value,"trial_*").Length);
        foreach(var entry in ids)File.WriteAllLines(Path.Combine(root,entry.Key+"_ids.txt"),entry.Value);
        File.WriteAllText(Path.Combine(root,"dataset_complete.txt"),"Pilot only; all planned scenes retained. No production authorization.\n");
    }
}
