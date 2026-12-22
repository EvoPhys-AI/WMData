def sustained_members(ts, edges, minimum_ms, kind):
    """Project assessed edge runs onto frame members; unknown edges never join runs."""
    values = ['unknown']*len(ts)
    for i in range(len(ts)):
        if any(0<j<len(ts) and edges[j] is not None for j in (i,i+1)):
            values[i]='false'
    intervals=[]
    start=None
    for i in range(1,len(ts)+1):
        low = i<len(ts) and edges[i] is True
        if low and start is None:
            start=i-1
        if not low and start is not None:
            duration=ts[i-1]-ts[start]
            if duration>=minimum_ms*1e6:
                values[start:i]=['true']*(i-start)
                intervals.append(dict(kind=kind,start_frame=start,end_frame_exclusive=i,
                                      start_timestamp_ns=ts[start],end_timestamp_ns=ts[i-1],duration_ns=duration))
            start=None
    return values,intervals
