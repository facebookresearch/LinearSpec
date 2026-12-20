# Third-party notices

## SGLang 0.5.21

The following portions of LinearSpec adapt [SGLang](https://github.com/sgl-project/sglang) code and remain under the [Apache License, Version 2.0](licenses/Apache-2.0.txt):

- [`src/linear_spec/runtime/sglang_gdn.py`](src/linear_spec/runtime/sglang_gdn.py) adapts the target verification and acceptance loop from `sglang/srt/speculative/dflash_worker_v2.py` to verify a block proposed by LinearSpec.
- [`src/linear_spec/runtime/multimodal.py`](src/linear_spec/runtime/multimodal.py) adapts speculative multimodal rotary position handling from `sglang/srt/model_executor/forward_batch_info.py` to cache position offsets.

```text
Copyright 2023-2024 SGLang Team

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```
