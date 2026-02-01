import json
import re

# 读取notebook
with open('Simulation_growth_miracle copyy.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# 替换规则 - 在所有cell中查找and替换
patterns_to_replace = [
    # 替换模式1: fit_amf_model_mle带有fix_x_init参数的调用
    (
        r'fit_amf_model_mle\s*\(\s*y_data_sim\s*,\s*fix_x_init\s*=\s*True\s*,\s*fixed_x_init_value\s*=\s*[0-9.]+\s*\)',
        'fit_amf_model_mle(y_data_sim)'
    ),
    # 替换模式2: 多行形式，带有参数
    (
        r'fit_amf_model_mle\s*\(\s*y_data_sim\s*,\s*\n\s*[^)]*fix_x_init[^)]*\)',
        'fit_amf_model_mle(y_data_sim)'
    ),
    # 替换模式3: country_data的调用
    (
        r'fit_amf_model_mle\s*\(\s*country_data\s*,\s*fix_x_init\s*=\s*True\s*,\s*fixed_x_init_value\s*=\s*[^)]*\)',
        'fit_amf_model_mle(country_data)'
    ),
    # 替换模式4: 多行country_data调用
    (
        r'fit_amf_model_mle\s*\(\s*country_data\s*,\s*\n\s*[^)]*fix_x_init[^)]*\)',
        'fit_amf_model_mle(country_data)'
    ),
]

# 遍历所有cells
for cell in nb['cells']:
    if cell.get('cell_type') == 'code':
        source = cell.get('source', [])
        if isinstance(source, list):
            source_text = ''.join(source)
        else:
            source_text = source
        
        # 应用所有替换模式
        for pattern, replacement in patterns_to_replace:
            source_text = re.sub(pattern, replacement, source_text, flags=re.DOTALL | re.MULTILINE)
        
        # 更新cell源代码
        if isinstance(source, list):
            # 转换回list of strings
            lines = source_text.split('\n')
            # 保留最后一行如果它是空的（保留最后的换行）
            if source_text.endswith('\n'):
                cell['source'] = [line + '\n' for line in lines[:-1]] if lines[:-1] else ['']
            else:
                cell['source'] = [line + '\n' for line in lines[:-1]] + [lines[-1]] if lines else ['']
        else:
            cell['source'] = source_text

# 保存更新的notebook
with open('Simulation_growth_miracle copyy.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print("Notebook updated successfully!")
print("All fit_amf_model_mle calls with fix_x_init parameters have been replaced.")
