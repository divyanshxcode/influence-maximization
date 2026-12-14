from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import threading,webbrowser,traceback,json,sys
from engine import run
url='http://127.0.0.1:8623'
lock=threading.Lock()
class API(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path=='/health':
            data=b'Ripple Live 2'
        elif self.path=='/':
            data=(Path(__file__).parent/'index.html').read_bytes().replace(b'data-live="no"',b'data-live="yes"',1)
        else:return self.send_error(404)
        self.send_response(200)
        self.send_header('Content-Type','text/html; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_POST(self):
        if self.path!='/run' or self.headers.get('Origin')!=url or self.headers.get('Host')!='127.0.0.1:8623' or self.headers.get('Content-Type')!='application/json':return self.send_error(403)
        length=int(self.headers.get('Content-Length',0))
        if not 0<length<=1024:return self.send_error(400)
        cfg=json.loads(self.rfile.read(length))
        self.send_response(200)
        self.send_header('Content-Type','application/x-ndjson')
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        def send(**kw):
            self.wfile.write((json.dumps(kw)+'\n').encode())
            self.wfile.flush()
        if not lock.acquire(False):return send(error='Another run is in progress. Try again when it finishes.')
        try:send(result=run(cfg,send))
        except (BrokenPipeError,ConnectionResetError):pass
        except Exception as e:
            traceback.print_exc()
            send(error=str(e))
        finally:lock.release()
if __name__=='__main__':
    try:server=ThreadingHTTPServer(('127.0.0.1',8623),API)
    except OSError:
        import urllib.request
        if urllib.request.urlopen(url+'/health',timeout=2).read(32)!=b'Ripple Live 2':raise
    else:
        print('Ripple Live is running at '+url+'  •  Press Control+C to stop.',flush=True)
        if '--quiet' not in sys.argv:webbrowser.open(url)
        try:server.serve_forever()
        except KeyboardInterrupt:pass
        sys.exit()
    webbrowser.open(url)
