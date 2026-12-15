#include <cassert>
#include <cstring>

#include "openssl/evp.h"

namespace {

void check_aes_ctr() {
  const EVP_CIPHER* cipher = EVP_aes_128_ctr();
  assert(cipher != nullptr);
  assert(EVP_CIPHER_key_length(cipher) == 16);
  EVP_CIPHER_CTX* ctx = EVP_CIPHER_CTX_new();
  assert(ctx != nullptr);
  unsigned char key[16] = {};
  unsigned char iv[16] = {};
  assert(EVP_EncryptInit_ex(ctx, cipher, nullptr, key, iv) == 1);
  EVP_CIPHER_CTX_free(ctx);
}

}  // namespace

int main() {
  check_aes_ctr();
  return 0;
}
