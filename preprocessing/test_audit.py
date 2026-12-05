"""Repeat the numerical audit with Python 3.11+ (standard library)."""

import csv
import importlib.util
import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from . import run_demo

from .feature_engineering import CURL_COLUMNS, FEATURE_COLUMNS, UnusableFrame, angle, extract_features, named_landmarks
from .prepare_dataset import prepare
from .run_demo import extract_video, frame_time
from .split_and_scale import split_dataset


ROOT = Path(__file__).resolve().parent
NAMES = ("shoulder", "hip", "knee", "ankle")
FRAME_SIZES = ((320, 240), (1920, 1080), (1080, 1920), (512, 512), (4096, 2160))


def points_for(pixels, w, h, side="right", score=0.9):
    return {f"{side}_{joint}": {"x": x / w, "y": y / h, "visibility": score}
            for joint, (x, y) in zip(NAMES, pixels)}


def fixture_rows():
    return [json.loads(line) for line in (ROOT / "example/landmarks.jsonl").read_text().splitlines()]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class PublicationAudit(unittest.TestCase):
    def test_empty_and_whitespace_duplicate_preserve_existing_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            src = folder / "input.jsonl"
            prior = {name: b"previous run" for name in ("features.csv", "rejected_frames.csv")}
            for name, content in prior.items():
                (folder / name).write_bytes(content)
            row = fixture_rows()[0]
            duplicate = dict(row, video_id=" " + row["video_id"] + " ")
            for contents, reason in [("\n  \n", "No input frames"),
                                     ("\n".join(map(json.dumps, (row, duplicate))), "duplicate")]:
                src.write_text(contents, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, reason):
                    prepare([src], folder)
                for name, content in prior.items():
                    self.assertEqual((folder / name).read_bytes(), content)
            # A real recording with only unusable frames still produces an audit trail.
            src.write_text(json.dumps(fixture_rows()[-1]), encoding="utf-8")
            self.assertEqual(prepare([src], folder)["rejected"], 1)
            self.assertEqual(read_csv(folder / "features.csv"), [])
            self.assertEqual(read_csv(folder / "rejected_frames.csv")[0]["reason"], "no_pose")

    def test_failed_demo_restores_the_previous_three_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            prior = {name: name.encode() for name in ("landmarks.jsonl", "features.csv", "rejected_frames.csv")}
            for name, content in prior.items():
                (folder / name).write_bytes(content)
            fixture = (ROOT / "example/landmarks.jsonl").read_bytes()
            def extract_stub(video, target, *args):
                target.write_bytes(fixture)
            real_replace = Path.replace
            def fail_last_install(path, dest):
                if dest == folder / "rejected_frames.csv" and not path.parent.name.startswith(".previous-run-"):
                    raise PermissionError("simulated write failure")
                return real_replace(path, dest)
            argv = ["run_demo.py", "clip.mp4", "--out", str(folder)]
            with patch.object(sys, "argv", argv), patch.object(run_demo, "extract_video", extract_stub):
                with patch.object(Path, "replace", fail_last_install), self.assertRaises(PermissionError):
                    run_demo.main()
                for name, content in prior.items():
                    self.assertEqual((folder / name).read_bytes(), content)
                run_demo.main()
            self.assertEqual((folder / "landmarks.jsonl").read_bytes(), fixture)
            self.assertEqual(len(read_csv(folder / "features.csv")), 3)
            self.assertEqual(len(read_csv(folder / "rejected_frames.csv")), 2)


class CurlAudit(unittest.TestCase):
    def test_curl_hand_calculation_and_mirror(self):
        # All lengths form 3:4:5 triangles or a vertical segment of 50 pixels.
        # Total arm = 100 px, wrist rise = 40 px, perpendicular elbow offset = 30 px.
        coordinates = {"shoulder": (80,70), "hip": (110,110),
                       "elbow": (80,120), "wrist": (50,80)}
        reference_angle = math.degrees(math.acos(4/5))
        expected = (reference_angle, reference_angle, reference_angle, .4, .3)
        for w,h,side,scale,sign in [(320,240,"right",1,1), (1080,1920,"left",2,-1)]:
            pose = {side+"_"+k: dict(x=(w/2 + sign*scale*x)/w,
                                     y=(h/4 + scale*y)/h, visibility=1.)
                    for k,(x,y) in coordinates.items()}
            values = extract_features(pose,w,h,exercise="bicep_curl",side=side)[2]
            for column,ref in zip(CURL_COLUMNS,expected):
                self.assertAlmostEqual(values[column],ref,places=11)

    def test_constructed_curls(self):
        # Three independent orientations from the downward vertical: shoulder->hip,
        # shoulder->elbow and elbow->wrist. Reference uses their known differences.
        rng = random.Random(168)
        for i in range(4000):
            w, h = FRAME_SIZES[i % len(FRAME_SIZES)]
            t, u, f = [rng.uniform(-math.pi, math.pi) for _ in range(3)]
            body, upper, fore = [min(w,h)*rng.uniform(.04,.14) for _ in range(3)]
            def advance(origin, direction, length):
                return origin[0]+length*math.sin(direction), origin[1]+length*math.cos(direction)
            shoulder = (w*.5,h*.5)
            hip = advance(shoulder,t,body)
            elbow = advance(shoulder,u,upper)
            wrist = advance(elbow,f,fore)
            side = ("right","left")[i%2]
            points = {f"{side}_{j}": dict(x=x/w,y=y/h,visibility=.87)
                      for j,(x,y) in zip(("hip","shoulder","elbow","wrist"),(hip,shoulder,elbow,wrist))}
            def difference(a,b):
                return abs((math.degrees(a-b)+180)%360-180)
            expected = (180-difference(u,f), difference(t,u), abs(math.degrees(t)),
                        -fore*math.cos(f)/(upper+fore),upper*abs(math.sin(t-u))/(upper+fore))
            selected,_,values = extract_features(points,w,h,exercise="bicep_curl",side=side)
            self.assertEqual(selected,side)
            self.assertEqual(tuple(values),CURL_COLUMNS)
            for key,want in zip(CURL_COLUMNS,expected):
                self.assertAlmostEqual(values[key],want,places=9)

    def test_fixed_active_arm_and_csv(self):
        points = [SimpleNamespace(x=0.,y=0.,visibility=0.) for _ in range(33)]
        for indices, wrist, score in [((12,24,14,16),(.6,.5),.8),
                                      ((11,23,13,15),(.5,.75),.99)]:
            for idx,(x,y) in zip(indices,[(.5,.25),(.5,.8),(.5,.5),wrist]):
                points[idx] = SimpleNamespace(x=x,y=y,visibility=score)
        raw = named_landmarks(points)
        def measure(data, side):
            return extract_features(data,320,240,exercise="bicep_curl",side=side)[2]
        self.assertEqual(measure(raw,"right")["elbow_angle_deg"],90)
        self.assertEqual(measure(raw,"left")["elbow_angle_deg"],180)
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            row=dict(video_id="curl_01",frame=0,width=320,height=240,exercise="bicep_curl",
                     active_side="right",label="reviewed_example",landmarks=raw)
            src=root/"in.jsonl"
            with src.open("w") as out:
                print(json.dumps(row),file=out)
                raw["right_wrist"]["visibility"]=.49
                print(json.dumps(dict(row,frame=1)),file=out)
            self.assertEqual(dict(prepare([src],root,exercise="bicep_curl")),{"kept":1,"rejected":1})
            record=read_csv(root/"features.csv")[0]
            self.assertEqual((record["side"],record["label"],float(record["elbow_angle_deg"])),
                             ("right","reviewed_example",90))
            self.assertNotIn("knee_angle_deg",record)
            self.assertIn("visibility",read_csv(root/"rejected_frames.csv")[0]["reason"])
            with self.assertRaisesRegex(ValueError,"expected exercise"):
                prepare([src],root,exercise="squat")


class SplitAudit(unittest.TestCase):
    def test_shared_participants_across_exercises(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            inputs=[]
            for exercise, feature in (("squat","knee_angle_deg"),("bicep_curl","elbow_angle_deg")):
                path=root/(exercise+".csv")
                inputs.append(path)
                with path.open("w",newline="") as f:
                    writer=csv.writer(f)
                    writer.writerow(["exercise","subject_id","video_id","frame",feature])
                    for subject in ("P1","P2","P3"):
                        for frame in range(2):
                            writer.writerow([exercise,subject if frame==0 else "",exercise+subject,frame,90])
            split_dataset(inputs,root/"output")
            partitions=[]
            for part in ("train","test"):
                data=read_csv(root/"output"/(part+".csv"))
                people={r["subject_id"] for r in data if r["subject_id"]}
                partitions.append(people)
                self.assertEqual({r["exercise"] for r in data},{"squat","bicep_curl"})
                for r in data:
                    self.assertIn(r["video_id"][len(r["exercise"]):],people)
                    values=(r["knee_angle_deg"],r["elbow_angle_deg"])
                    self.assertEqual(values,("90","") if r["exercise"]=="squat" else ("","90"))
            self.assertFalse(partitions[0] & partitions[1])
            self.assertEqual(partitions[0] | partitions[1],{"P1","P2","P3"})

    def test_grouped_split(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            src=root/"features.csv"
            def write(rows):
                with src.open("w",newline="") as f:
                    writer=csv.writer(f)
                    writer.writerow(["subject_id","video_id","frame","label","value"])
                    writer.writerows(rows)
            rows=[(f"P{i}",f"v{i}_{j}",k,"correct" if k else "",str(i+k/10))
                  for i in range(5) for j in range(2) for k in range(3)]
            write(rows)
            dest=root/"split"
            def run(**kw):
                return split_dataset([src],dest,**kw)
            self.assertEqual(run(),{"train":24,"test":6})
            train,test=(read_csv(dest/f"{part}.csv") for part in ("train","test"))
            for key in ("subject_id","video_id"):
                self.assertTrue({r[key] for r in train}.isdisjoint({r[key] for r in test}))
            self.assertCountEqual(train+test, read_csv(src))
            write(reversed(rows))
            run()
            self.assertCountEqual(test,read_csv(dest/"test.csv"))
            write([("",*r[1:]) for r in rows])
            run(test_size=.4)
            self.assertEqual(len({r["video_id"] for r in read_csv(dest/"test.csv")}),4)
            with self.assertRaisesRegex(ValueError,"lack a subject ID"):
                run(group_by="subject_id")
            write(rows[:1])
            with self.assertRaisesRegex(ValueError,"at least two"):
                run()
            write(rows+[rows[0]])
            with self.assertRaisesRegex(ValueError,"Duplicate"):
                run()
            write(rows+[("P9","v0_0",99,"","0")])
            with self.assertRaisesRegex(ValueError,"multiple subject"):
                run()
            with self.assertRaisesRegex(ValueError,"test_size"):
                run(test_size=1)


class GeometryAudit(unittest.TestCase):
    def test_constructed_poses(self):
        # Ground truth comes from the chosen segment bearings and lengths BEFORE
        # creating any joint coordinates. It never calls a measured-angle formula.
        rng = random.Random(2310168)
        max_angle, max_ratio = 0., 0.
        for i in range(12_000):
            w, h = FRAME_SIZES[i % len(FRAME_SIZES)]
            bearings = [rng.uniform(-180, 180) for _ in range(3)]  # ankle upwards
            lengths = [rng.uniform(.025, .115) * min(w, h) for _ in range(3)]
            shin, thigh, torso = bearings
            fraction = lengths[0] / (lengths[0] + lengths[1])
            def interior(first, second):
                return abs((first - second) % 360 - 180)
            expected = (interior(shin, thigh), interior(thigh, torso), abs(torso), abs(shin),
                        -(1-fraction) * math.cos(math.radians(thigh)),
                        fraction * abs(math.sin(math.radians(shin))))
            coords = [(w * .5, h * .5)]
            for bearing, length in zip(bearings, lengths):
                x, y = coords[-1]
                theta = math.radians(bearing)
                coords.append((x + length * math.sin(theta), y - length * math.cos(theta)))
            pose = points_for(reversed(coords), w, h)
            measured = extract_features(pose, w, h)[2]
            errors = [abs(measured[k]-truth) for k, truth in zip(FEATURE_COLUMNS, expected)]
            max_angle = max(max_angle, *errors[:4])
            max_ratio = max(max_ratio, *errors[4:])
        print(f"12,000 poses / 72,000 measurements: max angular error {max_angle:.3g} deg; "
              f"max ratio error {max_ratio:.3g}.")
        self.assertLess(max_angle, 1e-9)
        self.assertLess(max_ratio, 1e-12)

    def test_independent_triangle_and_projection(self):
        # Pythagorean reference: the knee vectors (-60,20) and (20,60)
        # are perpendicular. The hypotenuse of each segment is sqrt(4000).
        pts = [(85, 68), (105, 140), (165, 120), (185, 180)]
        def cosine_angle(a, b, c):
            ab, bc, ac = math.dist(a,b), math.dist(b,c), math.dist(a,c)
            return math.degrees(math.acos((ab*ab + bc*bc - ac*ac) / (2*ab*bc)))
        sh, hip, knee, ankle = pts
        reference = (90., cosine_angle(sh, hip, knee),
                     math.degrees(math.acos(72 / math.hypot(20, 72))),
                     math.degrees(math.acos(60 / math.sqrt(4000))),
                     1 / math.sqrt(40), 1 / math.sqrt(40))
        cases = [(320, 240, pts), (1920, 1080, pts), (1080, 1920, pts),
                 (320, 240, [(320-x,y) for x,y in pts]),
                 (640, 360, [(x*.7+45,y*.7+20) for x,y in pts])]
        for w, h, pixels in cases:
            measured = extract_features(points_for(pixels,w,h),w,h)[2]
            for k, ref in zip(FEATURE_COLUMNS, reference):
                self.assertAlmostEqual(measured[k], ref, places=11)
        # Orthographic yaw compresses horizontal distances; the real joint stays at 90.
        yaw_pts = [(x*math.cos(math.radians(45)), y) for x,y in pts]
        apparent = extract_features(points_for(yaw_pts,320,240),320,240)[2]["knee_angle_deg"]
        self.assertAlmostEqual(apparent, cosine_angle(*yaw_pts[1:]), places=11)
        print(f"Same 90-degree knee after simulated 45-degree camera yaw: {apparent:.6f} deg.")

    def test_extreme_angles_and_depth_sign(self):
        for end, want in [((1,0),0), ((0,1),90), ((0,-1),90), ((-1,0),180)]:
            self.assertEqual(angle((1,0), (0,0), end),want)
        self.assertAlmostEqual(angle((1,0),(0,0),(-1,1e-12)), 180-math.degrees(1e-12), places=12)
        with self.assertRaises(UnusableFrame):
            angle((0,0),(0,0),(1,1))
        for hip_y, sign in [(40, -1),(50, 0),(60, 1)]:
            xy=[(40,20),(40,hip_y),(60,50),(60,80)]
            got=extract_features(points_for(xy,100,100),100,100)[2]
            self.assertEqual((got["hip_depth_ratio"]>0)-(got["hip_depth_ratio"]<0),sign)

    def test_quality_rules_and_boundary(self):
        for pixels, ok in [(0,False),(.99,False),(1,True),(1.001,True)]:
            p = points_for([(31,50),(31+pixels,50),(61,50),(80,50)],1920,100)
            if ok:
                extract_features(p,1920,100)
            else:
                with self.assertRaisesRegex(UnusableFrame,"segment_under_one_pixel"):
                    extract_features(p,1920,100)
        for key, val in [("x",None),("x",float("nan")),("x",-0.01),("y",1.01),
                         ("x",True),("visibility",.499999),("visibility",False),
                         ("visibility",1.01),("y",float("inf")),("x","0.5")]:
            row=fixture_rows()[1]
            row["landmarks"]["right_knee"][key]=val
            with self.assertRaises(UnusableFrame):
                extract_features(row["landmarks"],320,240)
        raw=fixture_rows()[1]["landmarks"]
        raw["right_knee"]["visibility"]=.5
        self.assertEqual(extract_features(raw,320,240)[1],.5)
        for w in (0,-1,None,True,float("inf"),1.2,10**400):
            with self.assertRaisesRegex(UnusableFrame,"invalid_image_size"):
                extract_features(raw,w,240)
        for p in ({},None,[],["invalid"]):
            with self.assertRaises(UnusableFrame):
                extract_features(p,320,240)

    def test_side_mapping_and_fallback(self):
        # Literal anatomical indices are checked independently of the module constants.
        points=[SimpleNamespace(x=i/32,y=(32-i)/32,visibility=.9) for i in range(33)]
        mapped=named_landmarks(points)
        for name, idx in {"left_shoulder":11,"right_shoulder":12,"left_hip":23,"right_hip":24,
                          "left_knee":25,"right_knee":26,"left_ankle":27,"right_ankle":28}.items():
            self.assertEqual(mapped[name]["x"],idx/32)
            self.assertEqual(mapped[name]["y"],(32-idx)/32)
        self.assertEqual(extract_features(mapped,640,480)[0],"left")  # tie
        mapped["left_knee"]["visibility"]=.8
        self.assertEqual(extract_features(mapped,640,480)[0],"right")
        self.assertEqual(extract_features(mapped,640,480,side="left")[0],"left")
        mapped["right_knee"]["visibility"]=.1
        self.assertEqual(extract_features(mapped,640,480)[0],"left")
        with self.assertRaises(UnusableFrame):
            extract_features(mapped,640,480,side="right")
        points[27].x=float("nan")
        self.assertIsNone(named_landmarks(points)["left_ankle"]["x"])
        self.assertNotIn("right_ankle",named_landmarks(points[:28]))

    def test_dataset_and_live_parity(self):
        rows=fixture_rows()
        rows[1]["label"]="reviewed_example"
        rows[1]["subject_id"]="P01"
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            src=folder/"input.jsonl"
            src.write_text("\n".join(map(json.dumps,rows)),encoding="utf-8")
            counts=prepare([src],folder)
            self.assertEqual(dict(counts),{"kept":3,"rejected":2})
            accepted=read_csv(folder/"features.csv")
            rejected=read_csv(folder/"rejected_frames.csv")
            self.assertEqual([r["frame"] for r in accepted],["0","1","2"])
            self.assertEqual([r["frame"] for r in rejected],["3","4"])
            self.assertIn("low_or_invalid_visibility",rejected[0]["reason"])
            self.assertEqual(rejected[1]["reason"],"no_pose")
            self.assertEqual((accepted[1]["label"],accepted[1]["subject_id"]),("reviewed_example","P01"))
            for record in accepted:
                row=rows[int(record["frame"])]
                side,score,live=extract_features(row["landmarks"],row["width"],row["height"])
                self.assertEqual(record["side"],side)
                self.assertEqual(float(record["min_visibility"]),score)
                self.assertEqual(tuple(float(record[k]) for k in FEATURE_COLUMNS),tuple(live.values()))
            with self.assertRaisesRegex(ValueError,"duplicate"):
                prepare([src,src],folder)
            self.assertEqual(read_csv(folder/"features.csv"),accepted)
            self.assertEqual(read_csv(folder/"rejected_frames.csv"),rejected)

    def test_timestamps(self):
        last=None
        observed=[]
        for i, pos in enumerate((0,32,91,91,175,float("nan"))):
            last,source=frame_time(pos,i,25,last)
            observed.append((last,source))
        self.assertEqual(observed,[(0,"decoder"),(32,"decoder"),(91,"decoder"),
                                   (131,"fps_estimate"),(175,"decoder"),(215,"fps_estimate")])
        self.assertEqual(frame_time(float("nan"),0,0,None),(None,"unavailable"))

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "optional OpenCV video I/O test")
    def test_video_adapter_with_visible_markers(self):
        """Use a real encoded movie and a color-marker reader in place of MediaPipe."""
        import cv2
        import numpy as np

        # The mock detector receives RGB. Color positions come from decoded pixels.
        rgb_colors = ((255,0,0),(0,255,0),(0,0,255),(255,255,255))
        class MarkerReader:
            def __init__(self, **kwargs):
                pass
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def process(self, rgb):
                h,w=rgb.shape[:2]
                points=[SimpleNamespace(x=0.,y=0.,visibility=0.) for _ in range(33)]
                for color,idx in zip(rgb_colors,(12,24,26,28)):
                    y,x=np.where(np.all(abs(rgb.astype(int)-color)<50,axis=2))
                    if not x.size:
                        return SimpleNamespace(pose_landmarks=None)
                    points[idx]=SimpleNamespace(x=float(x.mean()/w),y=float(y.mean()/h),visibility=1.)
                return SimpleNamespace(pose_landmarks=SimpleNamespace(landmark=points))
        mock_mp=SimpleNamespace(solutions=SimpleNamespace(pose=SimpleNamespace(Pose=MarkerReader)))
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            movie=folder/"markers.avi"
            size=(320,240)
            writer=cv2.VideoWriter(str(movie),cv2.VideoWriter_fourcc(*"MJPG"),25,size)
            self.assertTrue(writer.isOpened(),"MJPEG writer unavailable")
            reference=[[(120,40),(120,100),(120,160),(120,220)],
                       [(85,68),(105,140),(165,120),(185,180)],[]]
            try:
                for coords in reference:
                    frame=np.zeros((size[1],size[0],3),dtype=np.uint8)
                    for pos,color in zip(coords,rgb_colors):
                        cv2.circle(frame,pos,8,color[::-1],-1)
                    writer.write(frame)
            finally:
                writer.release()
            path=folder/"landmarks.jsonl"
            with patch.dict(sys.modules,mediapipe=mock_mp):
                extract_video(movie,path,"markers","test")
            counts=prepare([path],folder)
            self.assertEqual(dict(counts),{"kept":2,"rejected":1})
            rows=[json.loads(s) for s in path.read_text().splitlines()]
            self.assertEqual([(r["frame"],r["width"],r["height"]) for r in rows],
                             [(i,*size) for i in range(3)])
            for i,r in enumerate(rows):
                self.assertAlmostEqual(r["time_ms"],i*40,places=4)
            for r,knee in zip(read_csv(folder/"features.csv"),(180.,90.)):
                self.assertAlmostEqual(float(r["knee_angle_deg"]),knee,delta=1.)


if __name__ == "__main__":
    unittest.main(verbosity=2)
