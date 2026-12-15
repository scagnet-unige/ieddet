"""Schemas of the event tables shared by every detector.

Whatever the detection algorithm (Envelope modelling, LightGBM, CNN), event tables always share
the same columns, column order and data types, enforced by the factories of this module:
EventFrame for the thresholded events, ScoredEventFrame for the scored candidates.
"""

import numpy as np
import pandas as pd


class EventFrame:
    """Schema factory of the event tables of every detector.

    The columns are onset and duration (seconds; first, as BIDS requires for an events TSV),
    channel, is_IED and is_HFO.

    Attributes:
        SCHEMA: Ordered mapping from column name to an empty Series of its data type.
    """
    
    # BIDS requires onset and duration as the first two columns of an events TSV
    SCHEMA = {
        "onset": pd.Series(dtype='float64'),
        "duration": pd.Series(dtype='float64'),
        "channel": pd.Series(dtype='str'),
        "is_IED": pd.Series(dtype='bool'),
        "is_HFO": pd.Series(dtype='bool')
    }

    @classmethod
    def build(cls, data: list[dict] = None) -> pd.DataFrame:
        """Builds an event DataFrame following SCHEMA.

        Missing columns are filled with defaults (False for booleans, NaN for floats, the empty string
        otherwise), extra columns are discarded and the column types are enforced.

        Args:
            data: Events as a list of dictionaries; None or an empty list gives an empty table.

        Returns:
            DataFrame with exactly the columns of SCHEMA, in schema order and with the schema types.
        """
        if not data:
            return pd.DataFrame(cls.SCHEMA)
            
        df = pd.DataFrame(data)
        
        for col, series in cls.SCHEMA.items():
            if col not in df.columns:
                if series.dtype == 'bool':
                    df[col] = False
                elif series.dtype == 'float64':
                    df[col] = np.nan
                else:
                    df[col] = ""
                    
        df = df.astype({k: v.dtype for k, v in cls.SCHEMA.items()})
        return df[list(cls.SCHEMA.keys())]


class ScoredEventFrame(EventFrame):
    """EventFrame schema extended with the detector score of every event.

    The extra column 'prob' holds a probability, or the envelope ratio for the Envelope detector.
    Produced by BaseIEDDetector.candidate_events for evaluation at arbitrary thresholds; a missing
    score is stored as NaN.

    Attributes:
        SCHEMA: EventFrame.SCHEMA followed by the float column 'prob'.
    """

    SCHEMA = {**EventFrame.SCHEMA, "prob": pd.Series(dtype='float64')}
