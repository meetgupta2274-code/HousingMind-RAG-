/**
 * SHA-256 (hex) of a request body.
 *
 * On AWS the API sits behind CloudFront, which signs every request to the Lambda function
 * URL (origin access control). For POST bodies AWS requires the body hash in the
 * `x-amz-content-sha256` header, and CloudFront cannot compute it, so the browser does.
 * Returns null where Web Crypto is unavailable (pages not served over HTTPS).
 */
export async function sha256Hex(text: string): Promise<string | null> {
  const subtle = (globalThis.crypto as Crypto | undefined)?.subtle as SubtleCrypto | undefined
  if (!subtle) return null
  const digest = await subtle.digest('SHA-256', new TextEncoder().encode(text))
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, '0')).join('')
}
