#!/usr/bin/env python3
"""
MCP浏览器自动化工具 - 添加一键生成故事+图片功能
"""

import asyncio
import json
from pathlib import Path
import subprocess
import time

class BrowserAutomation:
    """浏览器自动化工具类"""

    def __init__(self):
        self.frontend_url = "http://localhost:5174"
        self.backend_url = "http://localhost:8004/api"

    async def auto_generate_story_with_images(self):
        """自动化执行：一键生成故事+图片"""
        print("🚀 开始自动化：一键生成故事+图片")

        # 配置数据（根据用户要求）
        config = {
            "character_name": "亚托克斯",
            "input_text": "身披黑色恶魔铠甲、红色瞳孔，背后黑暗巨翼，手持炽红巨剑的暗裔战士；身形高大，肌肉紧绷，面容被战盔遮挡，气质冷酷寡言。",
            "num_pages": 6,
            "target_words": 35,
            "character_canon": {
                "hair": {"color": "unknown", "length": "unknown", "style": "unknown"},
                "eyes": {"color": "red"},
                "attire": {"dominant_color": "black", "category": "demonic armor"},
                "accessories": ["massive dark wings", "battle helmet with horns", "glowing crimson greatsword"],
                "body_type": "tall muscular build",
                "skin_color": "unknown"
            },
            "enable_canon_mode": True,
            "character_mode": "text",
            "lora_name": "亚托克斯5",
            "lora_scale": 1.0,
            "negative_prompt": "",
            "seed": None,
            "num_inference_steps": 25,
            "guidance_scale": 7.5
        }

        try:
            import httpx

            # 步骤1：生成故事
            print("\n📖 步骤1：生成故事...")
            async with httpx.AsyncClient(timeout=300) as client:
                story_response = await client.post(
                    f"{self.backend_url}/story/generate",
                    json=config
                )

                if story_response.status_code != 200:
                    print(f"❌ 故事生成失败: {story_response.status_code}")
                    return False

                story_data = story_response.json()
                print(f"✅ 故事生成成功! 生成 {len(story_data['pages'])} 页")
                print(f"🎨 图片蓝本: {story_data['image_blueprint'][:100]}...")

                # 步骤2：为每页生成图片
                print("\n🎨 步骤2：生成图片...")
                success_count = 0
                generated_files = []

                for i, page in enumerate(story_data['pages']):
                    print(f"\n--- 生成第 {page['page']} 页 ---")
                    print(f"📝 文本: {page['text'][:80]}...")

                    image_config = {
                        "scene_text": page['text'],
                        "character_blueprint": story_data['image_blueprint'],
                        "character_mode": config['character_mode'],
                        "lora_name": config['lora_name'],
                        "lora_scale": config['lora_scale'],
                        "negative_prompt": config['negative_prompt'],
                        "seed": None,  # 每页不同种子
                        "num_inference_steps": config['num_inference_steps'],
                        "guidance_scale": config['guidance_scale'],
                        "enable_canon_mode": config['enable_canon_mode'],
                        "character_canon": config['character_canon']
                    }

                    image_response = await client.post(
                        f"{self.backend_url}/image/generate",
                        json=image_config,
                        timeout=300
                    )

                    if image_response.status_code == 200:
                        image_data = image_response.json()
                        print(f"✅ 第 {page['page']} 页图片生成成功!")
                        print(f"📏 大小: {len(image_data['image_base64']) // 1024} KB")
                        print(f"🎲 种子: {image_data['seed']}")

                        # 保存图片
                        import base64
                        img_bytes = base64.b64decode(image_data['image_base64'].split(',')[1])
                        filename = f"/home/reggie/vscode_folder/story_gen/auto_generated_page_{page['page']}.png"

                        with open(filename, 'wb') as f:
                            f.write(img_bytes)
                        generated_files.append(filename)
                        print(f"💾 已保存: {filename}")

                        success_count += 1

                        # 自动在Chrome中打开图片
                        subprocess.run(["google-chrome", filename], check=False)
                        time.sleep(2)  # 等待图片加载

                    else:
                        print(f"❌ 第 {page['page']} 页图片生成失败: {image_response.status_code}")

                # 步骤3：总结和打开浏览器
                print(f"\n🎉 自动生成完成!")
                print(f"📊 成功率: {success_count}/{len(story_data['pages'])} ({success_count/len(story_data['pages'])*100:.1f}%)")

                if success_count > 0:
                    print("✅ 生成的图片文件:")
                    for file in generated_files:
                        print(f"  📄 {file}")

                    # 打开前端界面
                    subprocess.run(["google-chrome", self.frontend_url], check=False)
                    return True
                else:
                    print("❌ 没有成功生成任何图片")
                    return False

        except Exception as e:
            print(f"❌ 自动化过程中出错: {e}")
            return False

    async def open_frontend_with_config(self):
        """打开前端界面并自动填入配置"""
        print("🌐 打开前端界面...")

        # 创建一个简单的HTML注入脚本来自动填入配置
        auto_fill_script = """
        // 自动填入亚托克斯配置
        setTimeout(() => {
            // 设置角色名
            const nameInput = document.querySelector('input[placeholder*="角色名"], input[placeholder*="character"]');
            if (nameInput) nameInput.value = '亚托克斯';

            // 设置角色描述
            const descTextarea = document.querySelector('textarea[placeholder*="角色设定"], textarea[placeholder*="描述"]');
            if (descTextarea) descTextarea.value = '身披黑色恶魔铠甲、红色瞳孔，背后黑暗巨翼，手持炽红巨剑的暗裔战士；身形高大，肌肉紧绷，面容被战盔遮挡，气质冷酷寡言。';

            // 设置页数
            const pagesInput = document.querySelector('input[type="number"]');
            if (pagesInput) pagesInput.value = 6;

            // 设置每页字数
            const wordsInput = Array.from(document.querySelectorAll('input[type="number"]')).find(input =>
                input.placeholder && input.placeholder.toLowerCase().includes('word')
            );
            if (wordsInput) wordsInput.value = 35;

            // 选择LoRA
            const loraSelect = document.querySelector('select');
            if (loraSelect) {
                const options = Array.from(loraSelect.options);
                const aatroxOption = options.find(opt => opt.text.includes('亚托克斯5'));
                if (aatroxOption) loraSelect.value = aatroxOption.value;
            }

            console.log('✅ 配置已自动填入');
        }, 1000);
        """

        # 保存脚本到文件
        script_file = "/tmp/auto_fill.js"
        with open(script_file, 'w') as f:
            f.write(auto_fill_script)

        # 打开前端（实际使用中需要手动执行脚本）
        subprocess.run(["google-chrome", self.frontend_url], check=False)
        print(f"💡 请在浏览器控制台执行以下脚本来自动填入配置:")
        print(auto_fill_script)

# MCP工具函数
async def mcp_auto_generate():
    """MCP工具：一键生成故事+图片"""
    automation = BrowserAutomation()
    return await automation.auto_generate_story_with_images()

async def mcp_open_frontend():
    """MCP工具：打开前端界面"""
    automation = BrowserAutomation()
    return await automation.open_frontend_with_config()

if __name__ == "__main__":
    # 直接运行自动生成
    asyncio.run(mcp_auto_generate())