"""Regression checks on in-memory copies of board records. No board required."""
import unittest
from unittest.mock import patch
from pathlib import Path
import verify as v

ROOT=Path(__file__).resolve().parent


class Validation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=v.values(v.ROOT/"evidence/run1.jsonl")[0]

    def corrupt(self,mutate):
        data=v.values(ROOT/"challenge1.jsonl")
        mutate(data)
        with patch.object(v,"values",return_value=data),self.assertRaises(ValueError):
            v.load(ROOT/"challenge1.jsonl",1,self.h,False)

    def test_bad_order(self):
        self.corrupt(lambda d:d[1]["blocks"][0].__setitem__(0,"BBBBBBBB"))

    def test_skipped_load(self):
        self.corrupt(lambda d:d[-1]["runtime_check"].__setitem__("launch_sync",False))

    def test_truncated(self):
        self.corrupt(lambda d:d.pop(1))

    def test_nan(self):
        self.corrupt(lambda d:d[1]["checks"]["P"].__setitem__(1,float("nan")))

    def test_modified_grid(self):
        self.corrupt(lambda d:d[1]["grids"].__setitem__("Q",0))

    def test_invalid_timing(self):
        self.corrupt(lambda d:d[1]["blocks"][2][1].__setitem__(7,0))

    def test_different_input(self):
        (a,_),(z,_)=[v.load(ROOT/f"challenge{j}.jsonl",j,self.h,False) for j in (1,2)]
        z[8,31][0]["input_sha256"]=a[8,31][0]["input_sha256"]
        with self.assertRaises(ValueError):
            list(v.compare(a,z))

    def test_unchanged_times_not_replication(self):
        first=v.ROOT/"evidence"
        with self.assertRaises(ValueError):
            list(v.paired(first,first))


if __name__=="__main__":
    unittest.main()
