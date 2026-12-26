# MediaPipe's dependency graph imports sounddevice as a single module, not a
# package. The bundled contrib hook assumes it is a package and raises during
# analysis. Keep the module in the graph while skipping package-data probing.
hiddenimports = []
datas = []
binaries = []
