#!/usr/bin/env bash
set -euo pipefail

# Persist the shared release keystore outside ephemeral git worktrees so
# :phone and :wear keep identical Wear OS DataLayer signing certificates.
SIGNING_DIR="${VIBHERPUNK_SIGNING_DIR:-${HOME}/.android/vibherpunk-signing}"
KEYSTORE_PATH="${SIGNING_DIR}/local-signing.jks"
PROPS_PATH="${VIBHERPUNK_SIGNING_PROPS:-${HOME}/.android/vibherpunk-signing.properties}"
mkdir -p "${SIGNING_DIR}" "$(dirname "${PROPS_PATH}")"

JAVA_HOME_21="/opt/homebrew/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home"
if [[ -x "${JAVA_HOME_21}/bin/keytool" ]]; then
  KEYTOOL="${JAVA_HOME_21}/bin/keytool"
else
  KEYTOOL="keytool"
fi

if [[ ! -f "${KEYSTORE_PATH}" ]]; then
  PASS="$(openssl rand -hex 16)"
  "${KEYTOOL}" -genkeypair -v \
    -keystore "${KEYSTORE_PATH}" \
    -storetype PKCS12 \
    -alias vibherpunk-local \
    -keyalg RSA \
    -keysize 2048 \
    -validity 3650 \
    -storepass "${PASS}" \
    -keypass "${PASS}" \
    -dname "CN=Vibherpunk Local, O=Vibherpunk, C=US" >/dev/null 2>&1
  chmod 600 "${KEYSTORE_PATH}"
  cat > "${PROPS_PATH}" <<EOF
storeFile=${KEYSTORE_PATH}
storePassword=${PASS}
keyAlias=vibherpunk-local
keyPassword=${PASS}
EOF
  chmod 600 "${PROPS_PATH}"
  echo "Generated local signing keystore at ${KEYSTORE_PATH}"
else
  echo "Local signing keystore already exists at ${KEYSTORE_PATH}"
fi
