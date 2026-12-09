/*
 * Licensed under the MIT License.
 */
package ai.onnxruntime;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;

/** Sample cryptographic usage so that the CBOM of this project has at least one asset. */
final class CbomSample {

  private CbomSample() {}

  /**
   * Computes the SHA-256 digest of the input.
   *
   * @param input The text to hash.
   * @return The digest bytes.
   * @throws NoSuchAlgorithmException If SHA-256 is not available.
   */
  static byte[] sha256(String input) throws NoSuchAlgorithmException {
    MessageDigest digest = MessageDigest.getInstance("SHA-256");
    return digest.digest(input.getBytes(StandardCharsets.UTF_8));
  }
}
