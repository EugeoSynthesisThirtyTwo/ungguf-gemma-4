import gc
import os
import shutil
import glob
import torch
import json
import re
from safetensors.torch import save_file
from safetensors import safe_open
from gguf import GGUFReader, dequantize
from transformers import AutoModelForCausalLM, AutoTokenizer

# =====================================================================
# PART 1: THE UN-GGUF PROCESS (WITH GEMMA FIXES)
# =====================================================================

def copy_hf_metadata(base_model_path, output_path):
    print(f"[*] Copying metadata files from {base_model_path} to {output_path}...")
    target_extensions = ['*.json', '*.md', '*.txt', '*.model', '*.jinja']
    
    for ext in target_extensions:
        for filepath in glob.glob(os.path.join(base_model_path, ext)):
            filename = os.path.basename(filepath)
            if "safetensors.index.json" in filename:
                continue
            dest_path = os.path.join(output_path, filename)
            shutil.copy2(filepath, dest_path)

def get_hf_mapping(tensor_names):
    is_gemma = any("post_attention_norm.weight" in t for t in tensor_names)
    
    mapping = {
        "token_embd.weight": "model.language_model.embed_tokens.weight", 
        "output.weight": "lm_head.weight", 
        "output_norm.weight": "model.language_model.norm.weight", 
        "rope_freqs.weight": "model.rotary_emb.inv_freq", 
    }
    
    def mapper(gguf_name):
        if gguf_name in mapping:
            return mapping[gguf_name]
        
        match = re.match(r"blk\.(\d+)\.(.+)", gguf_name)
        if match:
            layer_idx = match.group(1)
            layer_type = match.group(2) 
            
            layer_mapping = {
                "attn_q.weight": "self_attn.q_proj.weight",
                "attn_k.weight": "self_attn.k_proj.weight",
                "attn_v.weight": "self_attn.v_proj.weight",
                "attn_output.weight": "self_attn.o_proj.weight",
                "ffn_gate.weight": "mlp.gate_proj.weight",
                "ffn_down.weight": "mlp.down_proj.weight",
                "ffn_up.weight": "mlp.up_proj.weight",
                "attn_norm.weight": "input_layernorm.weight",
                "attn_q_norm.weight": "self_attn.q_norm.weight",
                "attn_k_norm.weight": "self_attn.k_norm.weight",
                "post_attention_norm.weight": "post_attention_layernorm.weight",
                "post_ffw_norm.weight": "post_feedforward_layernorm.weight",
                "layer_output_scale.weight": "layer_scalar",
            }
            
            if is_gemma:
                layer_mapping["ffn_norm.weight"] = "pre_feedforward_layernorm.weight"
            else:
                layer_mapping["ffn_norm.weight"] = "post_attention_layernorm.weight"
            
            if layer_type in layer_mapping:
                return f"model.language_model.layers.{layer_idx}.{layer_mapping[layer_type]}"

        print(f"[!] Warning: Could not map tensor name '{gguf_name}'. Keeping original name.")
        return gguf_name

    return mapper

def convert_gguf_to_hf(gguf_path, base_model_path, output_path):
    if os.path.exists(output_path):
        shutil.rmtree(output_path)

    os.makedirs(output_path, exist_ok=True)
    copy_hf_metadata(base_model_path, output_path)
    
    print(f"\n[*] Loading GGUF weights from {gguf_path}...")
    reader = GGUFReader(gguf_path)
    
    tensor_names = [tensor.name for tensor in reader.tensors]
    name_mapper = get_hf_mapping(tensor_names)
    
    SHARD_MAX_SIZE = 5 * 1024 * 1024 * 1024  
    current_tensors = {}
    current_size = 0
    total_size = 0
    shard_idx = 1
    weight_map = {}

    print("[*] Dequantizing and sharding tensors...")
    
    for tensor in reader.tensors:
        # FIX: Skip RoPE frequencies because HF handles them dynamically 
        # and they do not exist in the original safetensors weights.
        if tensor.name == "rope_freqs.weight":
            continue
        
        data = dequantize(tensor.data, tensor.tensor_type)
        torch_shape = tuple(int(dim) for dim in tensor.shape)[::-1]
        
        # FIX 1: Use bfloat16 for Gemma to prevent layer norm precision loss
        reshaped_data = torch.tensor(data, dtype=torch.bfloat16).reshape(torch_shape)
        
        # FIX 2: Removed unpermute logic entirely. Gemma handles Q/K layouts differently than LLaMA.
            
        reshaped_data = reshaped_data.contiguous()
        hf_name = name_mapper(tensor.name)
        current_tensors[hf_name] = reshaped_data
        
        tensor_bytes = reshaped_data.numel() * reshaped_data.element_size()
        current_size += tensor_bytes
        total_size += tensor_bytes
        
        temp_shard_name = f"model-{shard_idx:05d}.safetensors"
        weight_map[hf_name] = temp_shard_name
        
        if current_size >= SHARD_MAX_SIZE:
            shard_path = os.path.join(output_path, temp_shard_name)
            print(f"    -> Saving {temp_shard_name} (Memory flushed)")
            save_file(current_tensors, shard_path)
            current_tensors.clear() 
            current_size = 0
            shard_idx += 1
            
    if current_tensors:
        temp_shard_name = f"model-{shard_idx:05d}.safetensors"
        shard_path = os.path.join(output_path, temp_shard_name)
        print(f"    -> Saving {temp_shard_name} (Final chunk)")
        save_file(current_tensors, shard_path)
        total_shards = shard_idx
    else:
        total_shards = shard_idx - 1

    print("\n[*] Building safetensors index map...")
    final_weight_map = {}
    for hf_name, old_shard_name in weight_map.items():
        s_idx = int(old_shard_name.split("-")[1].split(".")[0])
        new_shard_name = f"model-{s_idx:05d}-of-{total_shards:05d}.safetensors"
        final_weight_map[hf_name] = new_shard_name

    for i in range(1, total_shards + 1):
        old_path = os.path.join(output_path, f"model-{i:05d}.safetensors")
        new_path = os.path.join(output_path, f"model-{i:05d}-of-{total_shards:05d}.safetensors")
        if os.path.exists(old_path):
            os.rename(old_path, new_path)

    index_data = {
        "metadata": {"total_size": total_size},
        "weight_map": final_weight_map
    }
    index_path = os.path.join(output_path, "model.safetensors.index.json")
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index_data, f, indent=2)
        
    print(f"[*] Conversion complete! Successfully saved {total_shards} shards.")

# =====================================================================
# PART 2: THE RESTORATION PROCESS (MISSING TENSORS)
# =====================================================================

def build_tensor_map(hf_dir):
    """Helper function to build a map of tensor_name -> shard_filepath"""
    tensor_map = {}
    index_path = os.path.join(hf_dir, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            index = json.load(f)
            for tensor_name, shard_file in index.get("weight_map", {}).items():
                tensor_map[tensor_name] = os.path.join(hf_dir, shard_file)
    else:
        for file in os.listdir(hf_dir):
            if file.endswith(".safetensors"):
                filepath = os.path.join(hf_dir, file)
                with safe_open(filepath, framework="pt") as f:
                    for k in f.keys():
                        tensor_map[k] = filepath
    return tensor_map

def restore_missing_tensors(orig_dir, conv_dir):
    print("\n=======================================================")
    print("[*] STARTING MISSING TENSORS RESTORATION")
    print("=======================================================")
    
    orig_map = build_tensor_map(orig_dir)
    conv_map = build_tensor_map(conv_dir)
    
    missing_keys = set(orig_map.keys()) - set(conv_map.keys())
    
    if not missing_keys:
        print("[*] No missing tensors found! Model is structurally identical.")
        return

    print(f"[*] Found {len(missing_keys)} missing tensors. Restoring from original HF model...")
    
    SHARD_MAX_SIZE = 5 * 1024 * 1024 * 1024  # 5 GB limit per shard
    current_tensors = {}
    current_size = 0
    total_added_size = 0
    shard_idx = 1
    restored_weight_map = {}
    
    for idx, key in enumerate(missing_keys, 1):
        orig_path = orig_map[key]
        
        if idx <= 5 or idx % 20 == 0:
            print(f"    [{idx}/{len(missing_keys)}] Extracting: {key}")
            
        with safe_open(orig_path, framework="pt") as f:
            # FIX: .clone() forces the data into RAM, preventing a segfault 
            # when the file handle automatically closes at the end of the block.
            tensor = f.get_tensor(key).clone()
            current_tensors[key] = tensor
            
            tensor_bytes = tensor.numel() * tensor.element_size()
            current_size += tensor_bytes
            total_added_size += tensor_bytes
            
            shard_name = f"model-restored-{shard_idx:05d}.safetensors"
            restored_weight_map[key] = shard_name
            
        if current_size >= SHARD_MAX_SIZE:
            shard_path = os.path.join(conv_dir, shard_name)
            print(f"    -> Saving {shard_name} (Memory flushed)")
            save_file(current_tensors, shard_path)
            
            current_tensors.clear()
            gc.collect() 
            
            current_size = 0
            shard_idx += 1
            
    if current_tensors:
        shard_name = f"model-restored-{shard_idx:05d}.safetensors"
        shard_path = os.path.join(conv_dir, shard_name)
        print(f"    -> Saving {shard_name} (Final chunk)")
        save_file(current_tensors, shard_path)
        current_tensors.clear()
        gc.collect()
    
    print("\n[*] Updating model.safetensors.index.json...")
    index_path = os.path.join(conv_dir, "model.safetensors.index.json")
    
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            index_data = json.load(f)
            
        for key, s_name in restored_weight_map.items():
            index_data["weight_map"][key] = s_name
            
        if "metadata" in index_data and "total_size" in index_data["metadata"]:
            index_data["metadata"]["total_size"] += total_added_size
            
        with open(index_path, "w", encoding="utf-8") as f:
            json.dump(index_data, f, indent=2)
            
        print("[*] Updated model.safetensors.index.json successfully.")
    else:
        print("[!] Warning: model.safetensors.index.json not found in output directory.")
        
    print("[*] Restoration complete.")


# =====================================================================
# PART 3: THE COMPARISON PROCESS
# =====================================================================

def compare_models(orig_dir, conv_dir, tolerance=1e-2):
    print("\n=======================================================")
    print("[*] STARTING COMPARISON PHASE")
    print("=======================================================")
    
    orig_map = build_tensor_map(orig_dir)
    conv_map = build_tensor_map(conv_dir)

    orig_keys = set(orig_map.keys())
    conv_keys = set(conv_map.keys())

    missing_in_conv = orig_keys - conv_keys
    extra_in_conv = conv_keys - orig_keys

    print("\n--- Structural Comparison ---")
    if missing_in_conv:
        print(f"[!] Missing {len(missing_in_conv)} tensors in Converted Model:")
        for key in sorted(missing_in_conv):
            print(f"    -> {key}")
            
    if extra_in_conv:
        print(f"[!] Found {len(extra_in_conv)} extra tensors in Converted Model:")
        for key in sorted(extra_in_conv):
            print(f"    -> {key}")
            
    if not missing_in_conv and not extra_in_conv:
        print("[✓] Model structures match perfectly! No extra or missing tensors.")

    common_keys = sorted(orig_keys.intersection(conv_keys))
    print(f"\n--- Data Comparison ({len(common_keys)} shared tensors) ---")
    
    failed_tensors = []

    for idx, key in enumerate(common_keys, 1):
        orig_path = orig_map[key]
        conv_path = conv_map[key]

        if idx <= 5 or idx % 50 == 0:
            print(f"    [{idx}/{len(common_keys)}] Inspecting: {key}")

        if not os.path.exists(conv_path) or os.path.getsize(conv_path) == 0:
            print(f"[!] CRITICAL: Shard file is missing or 0 bytes: {conv_path}")
            failed_tensors.append(f"MISSING/EMPTY FILE for key: {key}")
            continue
            
        try:
            with safe_open(orig_path, framework="pt") as f_orig, safe_open(conv_path, framework="pt") as f_conv:
                t_orig = f_orig.get_tensor(key)
                t_conv = f_conv.get_tensor(key)
                
                if t_orig.shape != t_conv.shape:
                    failed_tensors.append(f"SHAPE MISMATCH: {key} | Orig: {list(t_orig.shape)} -> Conv: {list(t_conv.shape)}")
                    continue

                diff = torch.abs(t_orig - t_conv)
                max_diff = torch.max(diff).item()
                
                if max_diff > tolerance:
                    mae = torch.mean(diff.to(torch.float32)).item()
                    failed_tensors.append(f"DATA MISMATCH: {key} | Max Diff: {max_diff:.4f} | MAE: {mae:.4f}")

        except Exception as e:
            print(f"[!] Python caught an error opening {key}: {e}")
            failed_tensors.append(f"READ ERROR: {key}")
            continue

        gc.collect()

    print("\n--- Final Report ---")
    if failed_tensors:
        print(f"[!] {len(failed_tensors)} issues found during validation:")
        for fail in failed_tensors[:20]: 
            print(f"    {fail}")
    else:
        print(f"[✓] All tensors matched perfectly within tolerance ({tolerance})! No corruption detected.")

def test_chat_session(model_path):
    print("\n=======================================================")
    print("[*] STARTING MULTI-TURN CHAT SESSION")
    print("=======================================================")
    print(f"[*] Loading model from: {model_path}")
    
    try:
        # Load the tokenizer and model once outside the loop
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(
            model_path, 
            device_map="auto", 
            torch_dtype=torch.bfloat16
        )
        
        # Initialize an empty list to store the conversation history
        messages = []
        
        print("\n[*] Model loaded successfully! Type 'exit' or 'quit' to end the conversation.")
        
        # Start the multi-turn conversation loop
        while True:
            # 1. Get user input
            user_text = input("\nuser: ")
            
            # Check for an exit command
            if user_text.strip().lower() in ["exit", "quit"]:
                print("[*] Ending chat session. Goodbye!")
                break
                
            if not user_text.strip():
                continue
            
            # 2. Append the new user message to the ongoing history
            messages.append({"role": "user", "content": user_text})
            
            # 3. Apply the template to the ENTIRE history
            prompt = tokenizer.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True
            )
            
            # Tokenize the complete formatted history
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            
            # 4. Generate the next turn response
            outputs = model.generate(
                **inputs, 
                max_new_tokens=2048, 
                do_sample=False, 
                temperature=0.0,
                pad_token_id=tokenizer.eos_token_id
            )
            
            # Isolate only the new tokens generated in this specific turn
            input_length = inputs.input_ids.shape[1]
            response_tokens = outputs[0][input_length:]
            
            # Decode the response
            response = tokenizer.decode(response_tokens, skip_special_tokens=True)
            print(f"assistant: {response}")
            
            # 5. Append the assistant's response to history so it is remembered next turn
            messages.append({"role": "assistant", "content": response})
            
    except Exception as e:
        print(f"\n[!] Chat session failed. Error details:\n{e}")


# =====================================================================
# PART 4: EXECUTION PIPELINE
# =====================================================================

if __name__ == "__main__":
    # Your specified paths
    GGUF_FILE = r"path/to/your/gguf_file.gguf"
    ORIGINAL_HF_DIR = r"path/to/the/original/huggingface_files/gemma-4-31B-it"
    OUTPUT_DIR = r"path/to/the output/folder"

    # Step 1: Run the Ungguf Process
    print(f"STEP 1: Un-GGUFing {os.path.basename(GGUF_FILE)}...")
    convert_gguf_to_hf(GGUF_FILE, ORIGINAL_HF_DIR, OUTPUT_DIR)
    
    # Step 2: Restore Missing Tensors
    print(f"\nSTEP 2: Restoring any missing tensors...")
    restore_missing_tensors(ORIGINAL_HF_DIR, OUTPUT_DIR)
    
    # Step 3: Run the Comparison
    print(f"\nSTEP 3: Comparing generated output against Original HF... You can ignore the warnings if the gguf is from a fine-tuned model.")
    compare_models(ORIGINAL_HF_DIR, OUTPUT_DIR)
    
    # Step 4: Test the sanity of the model
    test_chat_session(OUTPUT_DIR)