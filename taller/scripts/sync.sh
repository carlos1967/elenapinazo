#!/bin/bash
set -e
SRC=/home/claude/exp/site-v2; DST=/home/claude/elenapinazo; BASE="${1:-https://carlos1967.github.io/elenapinazo/}"
cd "$DST"
find . -mindepth 1 -maxdepth 1 ! -name .git ! -name README.md ! -name CNAME ! -name assets ! -name versiones -exec rm -rf {} +
[ -f assets/og.jpg ] && cp assets/og.jpg /tmp/og-keep.jpg
rm -rf assets
cp -r "$SRC"/. "$DST"/
[ -f /tmp/og-keep.jpg ] && cp /tmp/og-keep.jpg assets/og.jpg
touch .nojekyll
python3 - "$DST/index.html" "$BASE" <<'PY'
import sys
p,base=sys.argv[1],sys.argv[2]
s=open(p,encoding='utf-8').read()
s=s.replace('<title>ELENA PINAZO · La Maison v2</title>','''<title>ELENA PINAZO · La Maison</title>
<meta name="robots" content="noindex, nofollow">
<meta name="description" content="Bolsos tejidos a mano, uno a uno, por Elena Pinazo.">
<meta name="theme-color" content="#0B0A09">
<meta property="og:type" content="website">
<meta property="og:title" content="ELENA PINAZO · La Maison">
<meta property="og:description" content="Bolsos tejidos a mano, uno a uno.">
<meta property="og:image" content="%sassets/og.jpg">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:url" content="%s">
<meta name="twitter:card" content="summary_large_image">''' % (base, base),1)
open(p,'w',encoding='utf-8').write(s)
PY
