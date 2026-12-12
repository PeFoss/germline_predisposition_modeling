"""Regression checks for BigQuery pandas dtype metadata on external Parquet."""

from datetime import date
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import Mock, patch
import json
import unittest
import pandas as pd
from germline_ablation.data.parquet import read_parquet_compatible


class ParquetCompatibilityChecks(unittest.TestCase):
    def test_ordinary_pandas_reads_keep_the_original_result(self):
        expected = pd.DataFrame({'person_id':[1]})
        with patch.object(pd, 'read_parquet', return_value=expected) as read:
            result = read_parquet_compatible('patients.parquet', columns=['person_id'])
        self.assertIs(result, expected)
        read.assert_called_once_with('patients.parquet', columns=['person_id'])

    def test_unknown_dbdate_metadata_falls_back_and_preserves_dates_nulls_and_columns(self):
        expected = pd.DataFrame({'person_id':[1,1,2], 'condition_start_date':[date(2020,1,2),date(2019,1,1),None]})
        table = Mock()
        table.to_pandas.return_value = expected
        parquet = ModuleType('pyarrow.parquet')
        parquet.read_table = Mock(return_value=table)
        arrow = ModuleType('pyarrow')
        arrow.parquet = parquet
        columns = ['person_id','condition_start_date']
        for dtype in ('dbdate','dbtime'):
            with self.subTest(dtype=dtype), patch.object(pd,'read_parquet',side_effect=TypeError(f"data type '{dtype}' not understood")), patch.dict('sys.modules',{'pyarrow':arrow,'pyarrow.parquet':parquet}):
                result = read_parquet_compatible('cancer.parquet', columns=columns)
            self.assertIs(result,expected)
            self.assertEqual(result.person_id.tolist(),[1,1,2])
            parsed = pd.to_datetime(result.condition_start_date, errors='coerce').dt.date
            self.assertEqual(parsed.iloc[:2].min(),date(2019,1,1))
            self.assertTrue(pd.isna(parsed.iloc[2]))
            parquet.read_table.assert_called_with('cancer.parquet', columns=columns)
            table.to_pandas.assert_called_with(ignore_metadata=True)

    def test_unrelated_errors_are_not_swallowed(self):
        for error in (TypeError('invalid input data'), ValueError('bad schema'), FileNotFoundError('missing.parquet')):
            with self.subTest(error=type(error).__name__), patch.object(pd,'read_parquet',side_effect=error):
                with self.assertRaises(type(error)) as caught:
                    read_parquet_compatible('cancer.parquet')
            self.assertIs(caught.exception,error)

    @unittest.skipUnless(find_spec('pyarrow') is not None, 'PyArrow is not installed in this verification environment')
    def test_real_arrow_date_file_with_unregistered_dbdate_metadata(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        values = [date(2020,1,2),date(2019,1,1),None]
        table = pa.table({'person_id':[1,1,2], 'condition_start_date':pa.array(values,type=pa.date32())})
        metadata = {'index_columns':[], 'column_indexes':[], 'columns':[
            {'name':'person_id','field_name':'person_id','pandas_type':'int64','numpy_type':'int64','metadata':None},
            {'name':'condition_start_date','field_name':'condition_start_date','pandas_type':'date','numpy_type':'dbdate','metadata':None}],
            'creator':{'library':'pyarrow','version':pa.__version__}, 'pandas_version':pd.__version__}
        table = table.replace_schema_metadata({b'pandas':json.dumps(metadata).encode()})
        with TemporaryDirectory() as directory:
            path=Path(directory)/'cancer.parquet'
            pq.write_table(table,path)
            before=path.read_bytes()
            # Force the reported pandas failure even if db-dtypes is registered.
            with patch.object(pd,'read_parquet',side_effect=TypeError("data type 'dbdate' not understood")):
                result=read_parquet_compatible(path,columns=['person_id','condition_start_date'])
            self.assertEqual(result.condition_start_date.tolist(),values)
            self.assertEqual(result.person_id.tolist(),[1,1,2])
            self.assertEqual(path.read_bytes(),before)


if __name__=='__main__':
    unittest.main(verbosity=2)
