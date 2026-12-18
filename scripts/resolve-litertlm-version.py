#!/usr/bin/env python3
import urllib.request, xml.etree.ElementTree as ET, zipfile, io, struct

base = "https://dl.google.com/dl/android/maven2/com/google/ai/edge/litertlm/litertlm-android"
try:
    xml_data = urllib.request.urlopen(f"{base}/maven-metadata.xml", timeout=15).read()
    root = ET.fromstring(xml_data)
    versions = [v.text.strip() for v in root.findall(".//versions/version") if v.text and v.text.strip()]
    for ver in reversed(versions):
        try:
            aar_bytes = urllib.request.urlopen(f"{base}/{ver}/litertlm-android-{ver}.aar", timeout=20).read()
            with zipfile.ZipFile(io.BytesIO(aar_bytes)) as aar:
                with zipfile.ZipFile(io.BytesIO(aar.read("classes.jar"))) as jar:
                    cls = jar.read("com/google/ai/edge/litertlm/Engine.class")
                    _, major = struct.unpack(">HH", cls[4:8])
                    if major <= 69:
                        print(ver)
                        raise SystemExit(0)
        except SystemExit:
            raise
        except Exception:
            continue
except SystemExit:
    raise
except Exception:
    pass
print("0.20.1")
