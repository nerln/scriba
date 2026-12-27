#!/bin/bash
# Firma Developer ID, notarizzazione e stapling di una app macOS.
#
# Generico di proposito: non c'è scritto niente di Scriba. Tutto quello che cambia da
# un'app all'altra passa da argomenti o variabili d'ambiente (vedi sotto), così lo
# stesso file va bene per qualunque altra app.
#
#   notarizza.sh [opzioni] Percorso/Nome.app
#
#   --identita "Developer ID Application: Nome (TEAMID)"   oppure DEVELOPER_ID
#   --entitlements file.entitlements                       oppure ENTITLEMENTS
#   --profilo nome-profilo-notarytool                      oppure NOTARY_PROFILE
#   --entitlements-annidato PERCORSO=FILE                  (ripetibile)
#                 entitlements di un helper, XPC o framework: PERCORSO è relativo al
#                 .app (per esempio Contents/XPCServices/Svc.xpc) e vale anche per
#                 quello che sta sotto. PERCORSO=- firma senza entitlements.
#   --zip-finale file.zip   dopo lo stapling, lo zip da distribuire (ditto)
#   --prova       prova a secco: niente conto sviluppatori, niente rete (vedi sotto)
#   --tieni       con --prova: non cancella la copia di lavoro e ne stampa il percorso
#   --controlla   solo i controlli su un'app già firmata, senza firmare né inviare
#   --ammetti-adhoc   con --controlla: accetta una firma ad-hoc (le prove)
#   -h, --help    questo testo
#
# NOTARY_TIMEOUT (default 60m): quanto notarytool aspetta l'esito prima di arrendersi.
#
# Il profilo lo crea l'utente, una volta, con `xcrun notarytool store-credentials`.
# Questo script non legge, non chiede e non stampa mai password o chiavi: le
# credenziali restano nel Portachiavi, dentro il profilo, e notarytool le usa da solo.
#
# Il modo vero (senza --prova) va lanciato da una persona, nel Terminale: il primo
# codesign chiede la password del Portachiavi di login per la chiave del Developer ID.
#
# Limite noto: gli entitlements di un helper annidato non si conservano da soli. Se un
# Mach-O annidato ne ha, lo script si ferma (codice 4) finché non si dice cosa farne
# con --entitlements-annidato.
#
# Codici di uscita (ognuno con un messaggio che dice cosa è andato storto):
#   2 argomenti   3 ambiente (identità, profilo, strumenti)   4 firma
#   5 controlli sulla firma   6 notarizzazione rifiutata o fallita
#   7 stapling    8 Gatekeeper (spctl)

set -euo pipefail

# --- messaggi -------------------------------------------------------------------
dire()    { printf '%s\n' "$*"; }
passo()   { printf '\n==> %s\n' "$*"; }
fallisci() {            # fallisci <codice> <messaggio...>
    local codice="$1"; shift
    printf '\nERRORE: %s\n' "$*" >&2
    exit "$codice"
}
# Mostra un comando esattamente come verrebbe lanciato, con le virgolette giuste.
# Nella prova i percorsi della copia temporanea si riscrivono con quelli dell'app vera,
# così i comandi stampati sono quelli da copiare.
APP_ORIG=""
mostra() {
    local a
    printf '   $'
    for a in "$@"; do
        [[ -n "$APP_ORIG" ]] && a="${a//"$APP"/$APP_ORIG}"
        printf ' %q' "$a"
    done
    printf '\n'
}

# Le chiavi di un file di entitlements, una per riga.
chiavi_di() { plutil -convert xml1 -o - "$1" | grep -o '<key>[^<]*</key>' | sed 's/<[^>]*>//g'; }

# get-task-allow lascia attaccare un debugger: Apple rifiuta la notarizzazione.
# Gli entitlements "com.apple.developer.*" sono riservati e vogliono un provisioning
# profile: con un Developer ID si possono avere, ma questo script non incorpora il
# profilo, quindi li rifiuta invece di produrre un'app che macOS poi uccide al lancio.
controlla_entitlements() {   # controlla_entitlements <file>; imposta CHIAVI
    CHIAVI="$(chiavi_di "$1")"
    if grep -qx 'com.apple.security.get-task-allow' <<<"$CHIAVI"; then
        fallisci 4 "$1 contiene com.apple.security.get-task-allow: Apple rifiuta la notarizzazione. Toglilo (è quello che Xcode aggiunge alle build di debug)."
    fi
    if grep -q '^com\.apple\.developer\.' <<<"$CHIAVI"; then
        fallisci 4 "$1 contiene entitlements com.apple.developer.*: non gestito da questo script (vogliono un provisioning profile da incorporare nell'app, che qui non si fa). Chiavi: $(grep '^com\.apple\.developer\.' <<<"$CHIAVI" | tr '\n' ' ')"
    fi
}

# --- argomenti ------------------------------------------------------------------
PROVA=0
SOLO_CONTROLLI=0
AMMETTI_ADHOC=0
TIENI=0
APP=""
ZIP_FINALE=""
DEVELOPER_ID="${DEVELOPER_ID:-}"
ENTITLEMENTS="${ENTITLEMENTS:-}"
NOTARY_PROFILE="${NOTARY_PROFILE:-}"
NOTARY_TIMEOUT="${NOTARY_TIMEOUT:-60m}"
OV_REL=()      # entitlements degli annidati: percorso relativo al .app...
OV_FILE=()     # ...e il file ("-" = nessuno), in due array paralleli (bash 3.2: niente array associativi)

usa() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prova)        PROVA=1 ;;
        --tieni)        TIENI=1 ;;
        --controlla)    SOLO_CONTROLLI=1 ;;
        --ammetti-adhoc) AMMETTI_ADHOC=1 ;;
        --identita)     [[ $# -ge 2 ]] || fallisci 2 "--identita vuole un valore"; DEVELOPER_ID="$2"; shift ;;
        --entitlements) [[ $# -ge 2 ]] || fallisci 2 "--entitlements vuole un valore"; ENTITLEMENTS="$2"; shift ;;
        --profilo)      [[ $# -ge 2 ]] || fallisci 2 "--profilo vuole un valore"; NOTARY_PROFILE="$2"; shift ;;
        --zip-finale)   [[ $# -ge 2 ]] || fallisci 2 "--zip-finale vuole un valore"; ZIP_FINALE="$2"; shift ;;
        --entitlements-annidato)
            [[ $# -ge 2 && "$2" == *=* ]] || fallisci 2 "--entitlements-annidato vuole PERCORSO=FILE (o PERCORSO=-)"
            rel="${2%%=*}"; rel="${rel%/}"; rel="${rel#/}"
            OV_REL+=("$rel"); OV_FILE+=("${2#*=}"); shift ;;
        -h|--help)      usa; exit 0 ;;
        -*)             fallisci 2 "opzione sconosciuta: $1 (prova --help)" ;;
        *)              [[ -z "$APP" ]] || fallisci 2 "un solo .app alla volta"; APP="$1" ;;
    esac
    shift
done

[[ -n "$APP" ]] || fallisci 2 "manca il percorso del .app (prova --help)"
[[ -d "$APP" && "$APP" == *.app ]] || fallisci 2 "non è un bundle .app: $APP"
[[ -f "$APP/Contents/Info.plist" ]] || fallisci 2 "manca $APP/Contents/Info.plist"
[[ $TIENI -eq 0 || $PROVA -eq 1 ]] || fallisci 2 "--tieni vale solo con --prova"
if [[ -n "$ENTITLEMENTS" ]]; then
    [[ -f "$ENTITLEMENTS" ]] || fallisci 2 "file entitlements non trovato: $ENTITLEMENTS"
    plutil -lint "$ENTITLEMENTS" >/dev/null 2>&1 \
        || fallisci 2 "il file entitlements non è un plist valido: $ENTITLEMENTS"
fi
for ((i = 0; i < ${#OV_REL[@]}; i++)); do
    [[ -n "${OV_REL[$i]}" && -e "$APP/${OV_REL[$i]}" ]] \
        || fallisci 2 "--entitlements-annidato: nel .app non c'è ${OV_REL[$i]}"
    [[ "${OV_FILE[$i]}" == "-" ]] && continue
    [[ -f "${OV_FILE[$i]}" ]] || fallisci 2 "--entitlements-annidato: file non trovato: ${OV_FILE[$i]}"
    plutil -lint "${OV_FILE[$i]}" >/dev/null 2>&1 \
        || fallisci 2 "--entitlements-annidato: non è un plist valido: ${OV_FILE[$i]}"
done

for strumento in codesign plutil file otool ditto xcrun spctl security; do
    command -v "$strumento" >/dev/null 2>&1 || fallisci 3 "manca lo strumento: $strumento"
done

# --- che modo siamo ---------------------------------------------------------------
# In prova la firma è ad-hoc ("-") e senza timestamp, perché il timestamp è un
# servizio di Apple e la prova non deve toccare la rete. Il resto è identico alla
# firma vera: stesso hardened runtime, stessi entitlements, stessi controlli.
# Così, se la prova passa, l'unica cosa che può ancora mancare è l'identità.
LAVORO=""
pulisci() { [[ $TIENI -eq 0 && -n "$LAVORO" && -d "$LAVORO" ]] && rm -rf "$LAVORO"; return 0; }
trap pulisci EXIT

if [[ $PROVA -eq 1 ]]; then
    ID_USATA="-"
    TIMESTAMP="--timestamp=none"
    AMMETTI_ADHOC=1
    # Mai sull'originale: la prova firma una copia in una cartella temporanea.
    LAVORO="$(mktemp -d "${PROVA_DIR:-${TMPDIR:-/tmp}}/notarizza-prova.XXXXXX")"
    APP_ORIG="$APP"
    # ditto e non cp -R: conserva i link simbolici dei framework e gli attributi
    # estesi come sono nell'app vera. Se un attributo (resource fork, Finder info) farebbe
    # fallire codesign nel modo vero, fa fallire anche la prova: è il suo mestiere.
    ditto "$APP" "$LAVORO/$(basename "$APP")"
    APP="$LAVORO/$(basename "$APP")"
    passo "PROVA A SECCO: lavoro su una copia in $LAVORO"
else
    ID_USATA="$DEVELOPER_ID"
    TIMESTAMP="--timestamp"
fi

# --- il bundle: cosa c'è dentro ---------------------------------------------------
NOME_ESEGUIBILE="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleExecutable' "$APP/Contents/Info.plist" 2>/dev/null)" \
    || fallisci 2 "Info.plist senza CFBundleExecutable"
PRINCIPALE="$APP/Contents/MacOS/$NOME_ESEGUIBILE"
[[ -f "$PRINCIPALE" ]] || fallisci 2 "l'eseguibile principale non esiste: $PRINCIPALE"
# Un eseguibile che non è un Mach-O (uno script di shell, per esempio) non si firma con
# questo script: la notarizzazione vuole un binario, e senza questo controllo l'elenco
# dei Mach-O resterebbe vuoto.
case "$(file -b "$PRINCIPALE")" in
    Mach-O*|*"Mach-O "*) ;;
    *) fallisci 2 "l'eseguibile principale non è un Mach-O (file dice: $(file -b "$PRINCIPALE")): $PRINCIPALE" ;;
esac

# Ogni file che è davvero un Mach-O, anche con un'estensione strana: `file` guarda i
# byte iniziali, non il nome. Le sole cose che non toccano la firma sono i link
# simbolici, che find -type f salta.
elenca_macho() {
    find "$APP" -type f -print0 | while IFS= read -r -d '' f; do
        case "$(file -b "$f")" in
            Mach-O*|*"Mach-O "*) printf '%s\0' "$f" ;;
        esac
    done
}
# Dal più profondo al più superficiale: un framework si firma dopo i suoi dylib.
ordina_per_profondita() {
    while IFS= read -r -d '' p; do
        local slash="${p//[^\/]/}"
        printf '%05d\t%s\0' "${#slash}" "$p"
    done | sort -z -r -n | while IFS=$'\t' read -r -d '' _ p; do printf '%s\0' "$p"; done
}
# Un *.bundle ha codice solo se il suo Info.plist dichiara un eseguibile. Quelli di sole
# risorse (come li fa SwiftPM) non si firmano a parte: li sigilla il bundle che li
# contiene, e `codesign` su una cartella senza Info.plist esce con "bundle format
# unrecognized".
ha_eseguibile() {
    local p
    for p in "$1/Contents/Info.plist" "$1/Info.plist" "$1/Resources/Info.plist" \
             "$1/Versions/Current/Resources/Info.plist"; do
        [[ -f "$p" ]] || continue
        /usr/libexec/PlistBuddy -c 'Print :CFBundleExecutable' "$p" >/dev/null 2>&1 && return 0
    done
    return 1
}
MACHO=()
while IFS= read -r -d '' f; do MACHO+=("$f"); done < <(elenca_macho | ordina_per_profondita)
# Bundle annidati con codice (framework, XPC, app helper, plugin e simili: i tipi di
# codice annidato che elenca man codesign), anch'essi dal più profondo.
ANNIDATI=()
RISORSE=()
while IFS= read -r -d '' d; do
    if [[ "$d" == *.bundle ]] && ! ha_eseguibile "$d"; then RISORSE+=("$d"); else ANNIDATI+=("$d"); fi
done < <(
    find "$APP/Contents" \( -name '*.framework' -o -name '*.xpc' -o -name '*.app' \
        -o -name '*.appex' -o -name '*.bundle' -o -name '*.plugin' -o -name '*.systemextension' \
        -o -name '*.qlgenerator' -o -name '*.mdimporter' -o -name '*.saver' \
        -o -name '*.prefPane' -o -name '*.kext' \) -type d -print0 | ordina_per_profondita)

passo "Contenuto di $(basename "$APP")"
dire "   eseguibile principale: Contents/MacOS/$NOME_ESEGUIBILE"
dire "   Mach-O trovati: ${#MACHO[@]}"
for f in ${MACHO[@]+"${MACHO[@]}"}; do dire "     - ${f#"$APP"/}"; done
dire "   bundle annidati con codice: ${#ANNIDATI[@]}"
for d in ${ANNIDATI[@]+"${ANNIDATI[@]}"}; do dire "     - ${d#"$APP"/}"; done
if [[ ${#RISORSE[@]} -gt 0 ]]; then
    dire "   bundle di sole risorse (non si firmano a parte, li sigilla l'app): ${#RISORSE[@]}"
    for d in "${RISORSE[@]}"; do dire "     - ${d#"$APP"/}"; done
fi

# --- controlli prima di firmare ---------------------------------------------------
passo "Controlli prima della firma"

CHIAVI=""
if [[ -n "$ENTITLEMENTS" ]]; then
    controlla_entitlements "$ENTITLEMENTS"
    dire "   entitlements: nessun get-task-allow, nessun com.apple.developer.*  OK"
else
    dire "   nessun file entitlements: l'app si firma senza (sicuro se non registra, non usa fotocamera, ecc.)"
fi
chiavi="$CHIAVI"
for ((i = 0; i < ${#OV_FILE[@]}; i++)); do
    [[ "${OV_FILE[$i]}" == "-" ]] || controlla_entitlements "${OV_FILE[$i]}"
done

# Le usage description: senza, macOS chiude l'app con un crash appena chiede il
# permesso, e l'utente non vede nemmeno la finestra. Si deducono da due indizi:
# l'entitlement dichiarato e i framework che l'eseguibile carica.
chiede() {  # chiede <chiave Info.plist> <perché>
    local valore
    valore="$(/usr/libexec/PlistBuddy -c "Print :$1" "$APP/Contents/Info.plist" 2>/dev/null || true)"
    if [[ -z "$valore" ]]; then
        fallisci 4 "manca $1 in Info.plist ($2). Senza, macOS chiude l'app quando chiede il permesso."
    fi
    dire "   $1 presente  OK ($2)"
}
LIBRERIE="$(otool -L "$PRINCIPALE" 2>/dev/null | tail -n +2)"
grep -qx 'com.apple.security.device.audio-input' <<<"$chiavi" \
    && chiede NSMicrophoneUsageDescription "entitlement audio-input"
grep -qx 'com.apple.security.device.camera' <<<"$chiavi" \
    && chiede NSCameraUsageDescription "entitlement camera"
grep -qx 'com.apple.security.personal-information.location' <<<"$chiavi" \
    && chiede NSLocationUsageDescription "entitlement location"
grep -qx 'com.apple.security.automation.apple-events' <<<"$chiavi" \
    && chiede NSAppleEventsUsageDescription "entitlement apple-events"
grep -q 'Speech.framework' <<<"$LIBRERIE" \
    && chiede NSSpeechRecognitionUsageDescription "l'eseguibile carica Speech.framework"
grep -q 'CoreBluetooth.framework' <<<"$LIBRERIE" \
    && chiede NSBluetoothAlwaysUsageDescription "l'eseguibile carica CoreBluetooth"

# Un eseguibile che apre il microfono senza l'entitlement non viene rifiutato: riceve
# silenzio digitale. Con l'hardened runtime è così per tutti, quindi lo si segnala.
if grep -qE 'AVFAudio|AVFoundation|CoreAudio' <<<"$LIBRERIE" \
   && ! grep -qx 'com.apple.security.device.audio-input' <<<"$chiavi"; then
    dire "   AVVISO: l'eseguibile carica framework audio ma gli entitlements non hanno audio-input."
    dire "           Se l'app registra, con l'hardened runtime sentirà silenzio."
fi

# Quali entitlements ha il Mach-O annidato $1 (o il bundle): `codesign -d` li legge dalla
# firma che c'è oggi, per esempio quella ad-hoc messa da `build.sh` con --deep.
entitlements_esistenti() { codesign -d --entitlements :- "$1" 2>/dev/null | grep -o '<key>[^<]*</key>' | sed 's/<[^>]*>//g' || true; }

# Il file di entitlements da usare per un percorso annidato: quello dell'indicazione
# più specifica (percorso più lungo) che è il percorso stesso o un suo antenato.
# Stampa il file, "-" (firma senza) o niente (nessuna indicazione).
ent_per() {   # ent_per <percorso assoluto dentro l'app>
    local i best=-1 bestlen=-1 base
    for ((i = 0; i < ${#OV_REL[@]}; i++)); do
        base="$APP/${OV_REL[$i]}"
        if [[ "$1" == "$base" || "$1" == "$base"/* ]] && [[ ${#base} -gt $bestlen ]]; then
            best=$i; bestlen=${#base}
        fi
    done
    [[ $best -ge 0 ]] && printf '%s' "${OV_FILE[$best]}"
    return 0
}

# Gli helper, gli XPC e i framework si firmano senza entitlements (gli entitlements
# dell'app non sono i loro: un helper con i permessi dell'app ne ha più del dovuto). Ma
# se uno ne ha di propri, per esempio un helper che registra con audio-input o un XPC
# sandboxed, firmarlo da zero glieli toglie in silenzio e la notarizzazione riesce su
# un'app rotta. Quindi qui ci si ferma, e l'utente dice cosa fare di ognuno. Non si
# usa --preserve-metadata=entitlements alla cieca: dopo un `--deep` (build.sh) gli
# helper hanno ricevuto gli entitlements dell'app, e li porterebbe avanti.
if [[ $SOLO_CONTROLLI -eq 0 ]]; then
    SENZA_INDICAZIONE=()
    for f in ${MACHO[@]+"${MACHO[@]}"}; do
        [[ "$f" == "$PRINCIPALE" ]] && continue
        [[ -z "$(ent_per "$f")" ]] || continue
        k="$(entitlements_esistenti "$f" | tr '\n' ' ')"
        [[ -z "$k" ]] || SENZA_INDICAZIONE+=("${f#"$APP"/}   [$k]")
    done
    if [[ ${#SENZA_INDICAZIONE[@]} -gt 0 ]]; then
        printf '\nERRORE: Mach-O annidati con entitlements propri, che la firma da zero perderebbe:\n' >&2
        printf '   - %s\n' "${SENZA_INDICAZIONE[@]}" >&2
        fallisci 4 "per ognuno indica cosa fare con --entitlements-annidato PERCORSO=FILE (il percorso può essere quello del bundle che lo contiene, e vale per tutto ciò che sta sotto), oppure PERCORSO=- se deve restare senza entitlements."
    fi
    dire "   Mach-O annidati: nessuno con entitlements da perdere  OK"
fi

# --- firma ------------------------------------------------------------------------
# Un solo posto dove si costruisce il comando di firma, usato sia per eseguirlo sia
# per stamparlo nella prova con l'identità vera al posto di "-".
comando_firma() {   # comando_firma <identità> <timestamp> <percorso> [entitlements]
    local id="$1" ts="$2" percorso="$3" ent="${4:-}"
    local c=(codesign --force --sign "$id" --options runtime "$ts")
    [[ -n "$ent" ]] && c+=(--entitlements "$ent")
    c+=("$percorso")
    printf '%s\0' "${c[@]}"
}
esegui_firma() {    # esegue (o, con STAMPA_SOLO=1, mostra) la firma di un percorso
    local args=()
    while IFS= read -r -d '' a; do args+=("$a"); done < <(comando_firma "$@")
    if [[ "${STAMPA_SOLO:-0}" -eq 1 ]]; then mostra "${args[@]}"; return 0; fi
    "${args[@]}" 2>&1 | sed 's/^/   /' || return "${PIPESTATUS[0]}"
}

firma_tutto() {   # firma dall'interno verso l'esterno; niente --deep, che Apple sconsiglia
    local id="$1" ts="$2" f e
    # 1. i Mach-O annidati, con gli entitlements che l'utente ha indicato per loro e
    #    senza altrimenti (vedi il controllo sopra).
    for f in ${MACHO[@]+"${MACHO[@]}"}; do
        [[ "$f" == "$PRINCIPALE" ]] && continue
        e="$(ent_per "$f")"; [[ "$e" == "-" ]] && e=""
        esegui_firma "$id" "$ts" "$f" "$e" || fallisci 4 "firma fallita su ${f#"$APP"/} (se codesign parla di resource fork o detritus: xattr -cr sull'app)"
    done
    # 2. i bundle annidati, con gli stessi entitlements del loro eseguibile
    for f in ${ANNIDATI[@]+"${ANNIDATI[@]}"}; do
        e="$(ent_per "$f")"; [[ "$e" == "-" ]] && e=""
        esegui_firma "$id" "$ts" "$f" "$e" || fallisci 4 "firma fallita sul bundle ${f#"$APP"/}"
    done
    # 3. il bundle principale, con gli entitlements: firma anche l'eseguibile principale
    esegui_firma "$id" "$ts" "$APP" "$ENTITLEMENTS" || fallisci 4 "firma fallita sul bundle principale (se codesign parla di resource fork o detritus: xattr -cr sull'app)"
}

# --- controlli sulla firma ------------------------------------------------------------
# L'identità di una firma: "adhoc", oppure il certificato foglia più il Team ID. Il solo
# Team ID non basta: una parte firmata «Apple Development» dello stesso Team avrebbe
# lo stesso TeamIdentifier e passerebbe.
identita_di() {   # identita_di <uscita di codesign -dvv>
    if grep -q '^Signature=adhoc' <<<"$1"; then printf 'adhoc'; return; fi
    printf '%s|%s' "$(grep -m1 '^Authority=' <<<"$1" | cut -d= -f2-)" \
                   "$(grep -m1 '^TeamIdentifier=' <<<"$1" | cut -d= -f2)"
}
controlla_firma() {
    local f det ents id_app id_f ok=1
    # L'identità del bundle principale è il riferimento: tutti gli altri devono averla uguale.
    det="$(codesign -dvv "$APP" 2>&1 || true)"
    id_app="$(identita_di "$det")"
    grep -q 'not signed at all' <<<"$det" && fallisci 5 "il bundle principale non è firmato: $APP"
    if [[ "$id_app" == "adhoc" ]]; then
        [[ $AMMETTI_ADHOC -eq 1 ]] \
            || fallisci 5 "il bundle principale ha una firma ad-hoc, che Apple non notarizza (con --ammetti-adhoc, per le prove): $APP"
    else
        [[ "${id_app##*|}" != "" && "${id_app##*|}" != "not set" ]] \
            || fallisci 5 "il bundle principale non ha TeamIdentifier: $APP"
    fi
    dire "   identità del bundle principale: $id_app"

    for f in ${MACHO[@]+"${MACHO[@]}"}; do
        det="$(codesign -dvv "$f" 2>&1 || true)"
        if grep -q 'not signed at all' <<<"$det"; then
            dire "   NON FIRMATO: ${f#"$APP"/}"; ok=0; continue
        fi
        id_f="$(identita_di "$det")"
        if [[ "$id_f" != "$id_app" ]]; then
            dire "   IDENTITÀ DIVERSA ($id_f invece di $id_app): ${f#"$APP"/}"; ok=0
        fi
        # La notarizzazione vuole un certificato Developer ID Application e un
        # timestamp sicuro di Apple su ogni Mach-O. In prova non ci sono (ad-hoc).
        if [[ "$id_app" != "adhoc" ]]; then
            grep -q '^Authority=Developer ID Application:' <<<"$det" \
                || { dire "   NON È UNA FIRMA «Developer ID Application»: ${f#"$APP"/}"; ok=0; }
            grep -q '^Timestamp=' <<<"$det" \
                || { dire "   SENZA TIMESTAMP: ${f#"$APP"/}"; ok=0; }
        fi
        # flags=0x10000(runtime) o 0x10002(adhoc,runtime): l'hardened runtime è acceso
        if ! grep -E '^CodeDirectory .*flags=0x[0-9a-f]+\(.*runtime' <<<"$det" >/dev/null; then
            dire "   HARDENED RUNTIME SPENTO: ${f#"$APP"/}"; ok=0
        fi
        ents="$(codesign -d --entitlements - "$f" 2>&1 || true)"
        if grep -q 'get-task-allow' <<<"$ents"; then
            dire "   get-task-allow PRESENTE: ${f#"$APP"/}"; ok=0
        fi
    done
    [[ $ok -eq 1 ]] || fallisci 5 "uno o più Mach-O non passano i controlli (elenco sopra)."
    dire "   ${#MACHO[@]} Mach-O: stessa identità, runtime acceso, nessun get-task-allow$([[ "$id_app" == adhoc ]] || printf ', Developer ID con timestamp')  OK"

    # --deep qui va bene: serve solo a verificare, non a firmare.
    codesign --verify --strict --deep --verbose=2 "$APP" 2>&1 | sed 's/^/   /' \
        || fallisci 5 "codesign --verify --strict --deep non passa"
    dire "   codesign --verify --strict --deep  OK"
}

# --- modo --controlla --------------------------------------------------------------------
if [[ $SOLO_CONTROLLI -eq 1 ]]; then
    passo "Controlli su un'app già firmata (non firmo, non invio)"
    controlla_firma
    dire; dire "Controlli superati."
    exit 0
fi

# --- modo --prova ------------------------------------------------------------------------
if [[ $PROVA -eq 1 ]]; then
    passo "Firma ad-hoc della copia, con hardened runtime e gli entitlements indicati"
    firma_tutto "$ID_USATA" "$TIMESTAMP"
    passo "Controlli sulla copia firmata"
    controlla_firma

    passo "I comandi che lancerei con l'identità vera (non li eseguo)"
    ID_MOSTRATA="${DEVELOPER_ID:-Developer ID Application: NOME (TEAMID)}"
    NOME_APP="$(basename "$APP" .app)"
    STAMPA_SOLO=1 firma_tutto "$ID_MOSTRATA" "--timestamp"
    mostra codesign --verify --strict --deep --verbose=2 "$APP"
    mostra ditto -c -k --keepParent "$APP" "$NOME_APP.zip"
    mostra xcrun notarytool submit "$NOME_APP.zip" --keychain-profile "${NOTARY_PROFILE:-NOME-PROFILO}" --wait --timeout "$NOTARY_TIMEOUT" --output-format json
    mostra xcrun notarytool log ID-DELL-INVIO --keychain-profile "${NOTARY_PROFILE:-NOME-PROFILO}"
    mostra xcrun stapler staple "$APP"
    mostra xcrun stapler validate "$APP"
    mostra spctl -a -t exec -vvv "$APP"
    mostra ditto -c -k --keepParent "$APP" "${ZIP_FINALE:-$NOME_APP-distribuzione.zip}"

    passo "Cosa manca per farlo davvero"
    mancano=0
    if [[ -n "$DEVELOPER_ID" ]] && security find-identity -v -p codesigning 2>/dev/null | grep -qF "$DEVELOPER_ID"; then
        dire "   [x] identità nel Portachiavi: $DEVELOPER_ID"
    else
        mancano=1
        dire "   [ ] identità \"Developer ID Application\" nel Portachiavi"
        security find-identity -v -p codesigning 2>/dev/null | grep -q 'Developer ID Application' \
            && dire "       (ce n'è almeno una: passala con --identita o DEVELOPER_ID)" \
            || dire "       oggi il Portachiavi non ne ha nessuna (security find-identity -v -p codesigning)"
    fi
    if [[ -n "$NOTARY_PROFILE" ]]; then
        dire "   [?] profilo notarytool \"$NOTARY_PROFILE\": non lo verifico in prova (servirebbe la rete e il conto)"
        mancano=1
    else
        mancano=1
        dire "   [ ] profilo notarytool (--profilo o NOTARY_PROFILE), creato con: xcrun notarytool store-credentials"
    fi
    [[ -z "$ENTITLEMENTS" ]] && dire "   [-] nessun entitlements indicato (ok solo se l'app non ne ha bisogno)"
    dire "   [ ] il modo vero lo lancia una persona, nel Terminale e non da una sessione di Claude: il primo"
    dire "       codesign chiede la password del Portachiavi di login (si sceglie «Consenti sempre»)"
    [[ $TIENI -eq 1 ]] && dire "TENUTO: $APP"
    dire
    [[ $mancano -eq 1 ]] && dire "Prova superata: firma, runtime, entitlements e usage description sono a posto. Manca solo quanto sopra."
    exit 0
fi

# --- modo vero ---------------------------------------------------------------------------
passo "Controlli sull'ambiente"
[[ -n "$DEVELOPER_ID" ]] || fallisci 3 "manca l'identità: --identita \"Developer ID Application: Nome (TEAMID)\" o DEVELOPER_ID"
[[ "$DEVELOPER_ID" == "Developer ID Application:"* ]] \
    || fallisci 3 "l'identità deve cominciare con \"Developer ID Application:\" (un certificato \"Apple Development\" non si notarizza): $DEVELOPER_ID"
security find-identity -v -p codesigning 2>/dev/null | grep -qF "$DEVELOPER_ID" \
    || fallisci 3 "l'identità non è nel Portachiavi: $DEVELOPER_ID (security find-identity -v -p codesigning)"
[[ -n "$NOTARY_PROFILE" ]] || fallisci 3 "manca il profilo notarytool: --profilo NOME o NOTARY_PROFILE (si crea con: xcrun notarytool store-credentials NOME)"
xcrun --find notarytool >/dev/null 2>&1 || fallisci 3 "xcrun non trova notarytool: servono gli strumenti da riga di comando di Xcode 13 o più recenti"
xcrun --find stapler >/dev/null 2>&1 || fallisci 3 "xcrun non trova stapler"
dire "   identità e strumenti  OK"

# Il Portachiavi entra in gioco anche qui, non solo in store-credentials: il primo
# codesign chiede la chiave privata del Developer ID, e macOS mostra una finestra con la
# password di login. Dentro il sandbox di una sessione di Claude un processo non trova il
# Portachiavi e macOS offre di reimpostarlo, cosa che perde le sue voci.
dire
dire "   Ora codesign userà la chiave privata del Developer ID. Se macOS chiede la password"
dire "   del Portachiavi di login, scrivila lì e scegli «Consenti sempre». Se compare"
dire "   «Portachiavi non trovato», NON reimpostarlo: chiudi e rilancia da un Terminale normale."

passo "Firma (dall'interno verso l'esterno, hardened runtime, timestamp)"
firma_tutto "$DEVELOPER_ID" "--timestamp"
passo "Controlli sulla firma"
controlla_firma

passo "Zip per l'invio"
ZIPDIR="$(mktemp -d "${TMPDIR:-/tmp}/notarizza-zip.XXXXXX")"
LAVORO="$ZIPDIR"   # lo toglie trap alla fine
ZIP="$ZIPDIR/$(basename "$APP" .app).zip"
ditto -c -k --keepParent "$APP" "$ZIP" || fallisci 6 "ditto non ha creato lo zip"
dire "   $ZIP"

# L'esito si legge dal JSON con plutil, non con grep sul testo: il formato a video può
# cambiare, quello JSON è fatto per gli script. In JSON notarytool non mostra
# l'avanzamento (lo dice la sua pagina man): l'uscita compare solo a lavoro finito.
json_valore() { plutil -extract "$2" raw -o - "$1" 2>/dev/null || true; }   # json_valore <file> <chiave>

passo "Notarizzazione (notarytool submit --wait, al più $NOTARY_TIMEOUT: può durare qualche minuto)"
dire "   (nessun avanzamento a video: l'esito compare alla fine)"
USCITA="$ZIPDIR/notarytool.json"
ERRORI="$ZIPDIR/notarytool.err"
set +e
xcrun notarytool submit "$ZIP" --keychain-profile "$NOTARY_PROFILE" --wait \
    --timeout "$NOTARY_TIMEOUT" --output-format json >"$USCITA" 2>"$ERRORI"
CODICE=$?
set -e
[[ -s "$ERRORI" ]] && sed 's/^/   notarytool: /' "$ERRORI" >&2
ID_INVIO="$(json_valore "$USCITA" id)"
STATO="$(json_valore "$USCITA" status)"
# Se l'invio non riporta lo stato (per esempio è scaduto il tempo), lo si chiede a parte.
if [[ -n "$ID_INVIO" && -z "$STATO" ]]; then
    xcrun notarytool info "$ID_INVIO" --keychain-profile "$NOTARY_PROFILE" --output-format json >"$ZIPDIR/info.json" 2>/dev/null || true
    STATO="$(json_valore "$ZIPDIR/info.json" status)"
fi
dire "   id invio: ${ID_INVIO:-sconosciuto}   stato: ${STATO:-sconosciuto}"
if [[ -z "$ID_INVIO" ]]; then
    sed 's/^/   /' "$USCITA" >&2 || true
    fallisci 6 "notarytool non ha restituito un id d'invio (uscita: $CODICE): l'invio non è partito. Controlla il profilo e la rete."
fi

# Il log si scarica sempre, anche se l'esito è Accepted: Apple scrive di guardarlo in ogni
# caso, perché un'accettazione può portarsi dietro avvisi.
LOG="$ZIPDIR/log.json"
xcrun notarytool log "$ID_INVIO" --keychain-profile "$NOTARY_PROFILE" "$LOG" >/dev/null 2>&1 || true
if [[ -s "$LOG" ]]; then
    dire "   --- log di notarytool per l'invio $ID_INVIO ---"
    sed 's/^/   /' "$LOG"
else
    dire "   (log non disponibile: xcrun notarytool log $ID_INVIO --keychain-profile $NOTARY_PROFILE)"
fi

if [[ $CODICE -ne 0 || "$STATO" != "Accepted" ]]; then
    if [[ "$STATO" == "In Progress" ]]; then
        fallisci 6 "scaduto il tempo ($NOTARY_TIMEOUT) con l'invio ancora in corso. Apple continua: xcrun notarytool wait $ID_INVIO --keychain-profile $NOTARY_PROFILE, poi stapler staple a mano."
    fi
    fallisci 6 "notarizzazione non riuscita (stato: ${STATO:-sconosciuto}, uscita di notarytool: $CODICE)"
fi
dire "   Accepted"

passo "Stapling"
xcrun stapler staple "$APP" || fallisci 7 "stapler staple non è riuscito"
xcrun stapler validate "$APP" || fallisci 7 "stapler validate non passa"

# Gatekeeper accetta anche per un motivo sbagliato: con la valutazione spenta
# (spctl --status dice «disabled») spctl dice accepted senza guardare niente. Il segno
# che ha guardato davvero è la riga source=Notarized Developer ID.
passo "Gatekeeper"
SPCTL="$(spctl -a -t exec -vvv "$APP" 2>&1)" || { sed 's/^/   /' <<<"$SPCTL" >&2; fallisci 8 "spctl rifiuta l'app"; }
sed 's/^/   /' <<<"$SPCTL"
grep -q '^source=Notarized Developer ID' <<<"$SPCTL" \
    || fallisci 8 "spctl accetta ma non dice source=Notarized Developer ID: o Gatekeeper è spento (spctl --status) o il ticket non è quello atteso."

# Lo zip che serve all'invio non si stapla e non è quello da distribuire: se ne fa uno
# nuovo, con l'app che ora ha il ticket dentro. Un .dmg è un altro discorso: va firmato,
# notarizzato e staplato a sua volta, e questo script non lo fa.
NOME_FINALE="${ZIP_FINALE:-$(basename "$APP" .app)-distribuzione.zip}"
if [[ -n "$ZIP_FINALE" ]]; then
    ditto -c -k --keepParent "$APP" "$ZIP_FINALE" || fallisci 7 "ditto non ha creato lo zip finale"
    dire; dire "   zip da distribuire: $ZIP_FINALE"
else
    dire; dire "   per distribuire, uno zip nuovo dell'app con il ticket:"
    mostra ditto -c -k --keepParent "$APP" "$NOME_FINALE"
fi
dire; dire "Fatto: $APP è firmata, notarizzata e con il ticket allegato."
