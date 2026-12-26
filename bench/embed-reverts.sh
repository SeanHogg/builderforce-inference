# Throwaway: takes one fix out at a time; its regression test must run and fail.
bad=0
without() { # <what> <file> <sed> <package> <target flags> <test>
  sed -i "$3" "$2"
  if git diff --quiet; then echo "NOT TAKEN OUT: $1"; bad=1; return; fi
  out=$(cargo test --locked -p $4 $5 -- "$6" 2>&1)
  if echo "$out" | grep -q "^test .*$6.* \.\.\. FAILED"; then
    echo "FAILS AS IT MUST: $1"; echo "$out" | grep -A4 'panicked at' | head -5
  else echo "DID NOT FAIL: $1"; echo "$out" | tail -30; bad=1; fi
  git checkout -q -- crates
}
without 'NFC' crates/bfi-runtime/src/tokenize.rs 's/!self.embed_recipe.nfc ||/true ||/' bfi-runtime --lib regression_a_decomposed_character
without 'weights' crates/bf-index/src/search.rs 's|2.0 / (1.0 + how.vector_weight)|1.0|; s|how\.k |60.0 |' bf-index --lib regression_a_better_vector_list
without 'share of the vectors' crates/bf-index/src/index/vectors.rs 's/if min_share > 0.0 \&\&/if min_share > 9.0 \&\&/' bf-index '--test vectors_of_two_builds' regression_a_few_vectors
without 'notice' crates/bf-context/src/api.rs 's/= reg.search_notice()/= None::<String>/' bf-context '--test index_command' regression_a_search_without_its_model
without 'revision in the fingerprint' crates/bf-context/src/embedder.rs 's/revision: recipe.revision, fusion })/revision: bfi_models::EMBED_RECIPE_REVISION, fusion })/' bf-context --lib regression_a_model_brings
without 'revision in the answer' crates/bfi-engine/src/embed.rs 's/"revision": recipe.revision/"revision": bfi_models::EMBED_RECIPE_REVISION/' bfi-engine --lib regression_a_model_reports
without 'cut' crates/bfi-engine/src/embed.rs 's/[*][*]tokens > 0/**tokens > 99999/' bfi-engine --lib regression_the_response_says
without 'end token of the recipe' crates/bfi-runtime/src/tokenize/embed.rs 's/if let Some(needs) = recipe.end_token {/if let Some(needs) = recipe.end_token.filter(|_| false) {/' bfi-runtime --lib regression_a_model_with_a_recipe
without 'chat end token' crates/bfi-runtime/src/tokenize/embed.rs 's/ends_a_turn(&piece).then_some/(ends_a_turn(\&piece) \&\& false).then_some/' bfi-runtime --lib regression_an_embedding_file_with_the_end
without 'no end token' crates/bfi-runtime/src/tokenize/embed.rs 's/else { return Some(Self::NoEndToken) }/else { return None }/' bfi-runtime --lib regression_an_embedding_file_without
without 'pooling' crates/bfi-runtime/src/tokenize/embed.rs 's/filter(|p| \*p != POOLING_LAST)/filter(|p| *p == 99)/' bfi-runtime --lib regression_a_file_that_declares_another
without 'refusal over HTTP' crates/bfi-runtime/src/tokenize.rs 's/embed_refusal: EmbedRefusal::of(h)/embed_refusal: None/' bfi-server --lib regression_a_file_not_for_embedding
without 'refusal in the index' crates/bf-context/src/embedder.rs 's/if let Some(refusal) = bfi_runtime::EmbedRefusal::of(file.header())/if let Some(refusal) = bfi_runtime::EmbedRefusal::of(file.header()).filter(|_| false)/' bf-context --lib regression_a_file_with_another_end_token
exit $bad
