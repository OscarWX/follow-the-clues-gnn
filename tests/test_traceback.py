from clues.traceback import backtick_identifiers, parse_tracebacks

ISSUE = '''
Calling `Session.request()` with a bad proxy crashes:

```
Traceback (most recent call last):
  File "/home/u/app.py", line 3, in <module>
    s.get(url)
  File "/usr/lib/python3.11/site-packages/requests/sessions.py", line 602, in get
    return self.request("GET", url, **kwargs)
  File "C:\\Python311\\Lib\\site-packages\\requests\\adapters.py", line 513, in send
    raise ProxyError(e, request=request)
requests.exceptions.ProxyError: HTTPSConnectionPool(host='x', port=443)
```
'''


def test_frames_in_order_with_exception():
    (tb,) = parse_tracebacks(ISSUE)
    assert [f.func for f in tb.frames] == ["<module>", "get", "send"]
    assert tb.frames[1].line == 602
    assert tb.frames[1].module_path == "requests/sessions.py"
    assert tb.frames[2].module_path == "requests/adapters.py"
    assert tb.exc_type == "requests.exceptions.ProxyError"


def test_chained_tracebacks():
    text = (
        "Traceback (most recent call last):\n"
        '  File "a.py", line 1, in f\n'
        "KeyError: 'x'\n\n"
        "During handling of the above exception, another exception occurred:\n\n"
        "Traceback (most recent call last):\n"
        '  File "b.py", line 2, in g\n'
        "ValueError: bad\n"
    )
    tbs = parse_tracebacks(text)
    assert [tb.exc_type for tb in tbs] == ["KeyError", "ValueError"]


def test_no_traceback():
    assert parse_tracebacks("just a feature request") == []


def test_backtick_identifiers():
    assert backtick_identifiers(ISSUE) == ["Session.request"]
