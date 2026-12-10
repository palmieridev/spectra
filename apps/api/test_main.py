import os
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile
from zlib import error as DecompressionError

import numpy as np

from main import Snapshot, app, lifespan


class SnapshotStartupTests(unittest.IsolatedAsyncioTestCase):
    async def test_non_array_member_leaves_snapshot_unavailable(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sdss.npz"
            with ZipFile(path, "w") as archive:
                archive.writestr("spectra.npy", "flux\n0.8\n1.2\n")
                columns = {"wavelength": [3800, 3801], "plate": [1], "mjd": [2], "fiberID": [3]}
                for name, values in columns.items():
                    buffer = BytesIO()
                    np.save(buffer, values, allow_pickle=False)
                    archive.writestr(f"{name}.npy", buffer.getvalue())

            with patch.dict(os.environ, SPECTRA_SNAPSHOT=str(path)):
                with self.assertLogs("main", level="WARNING"):
                    async with lifespan(app):
                        self.assertIsNone(app.state.snapshot)

    async def test_decompression_failure_leaves_snapshot_unavailable(self):
        error = DecompressionError("could not decompress SDSS snapshot")
        with patch.object(Snapshot, "load", side_effect=error):
            with self.assertLogs("main", level="WARNING"):
                async with lifespan(app):
                    self.assertIsNone(app.state.snapshot)
