# Upload All — คู่มือตั้งค่า API (ครั้งเดียวจบ)

ใช้ [upload_all.py](file:///e:/Anti-short/engine/upload_all.py) ยิงคลิปผ่าน **Official API** ครบทั้ง 4 แพลตฟอร์ม (ปลอดภัยต่อการสร้างรายได้ ไม่เสี่ยงโดนแบน)

---

## 1. เตรียมไฟล์ `.env` และไลบรารี YouTube
```powershell
copy e:\Anti-short\.env.example e:\Anti-short\.env
pip install google-api-python-client google-auth-oauthlib google-auth-httplib2
```

## 2. ขอ Key 3 ชุด (ทำครั้งเดียว)
1. **YouTube (`YT_CLIENT_SECRETS`)**  
   Google Cloud Console → เปิด **YouTube Data API v3** → สร้าง OAuth Client (**Desktop app**) → ดาวน์โหลด JSON ไปวางที่ `e:\Anti-short\secrets\yt_client_secrets.json` *(รันครั้งแรกจะเปิดหน้าเว็บให้กดยอมรับครั้งเดียว แล้วเก็บ token อัตโนมัติ)*
2. **Facebook + Instagram (`META_PAGE_ID`, `META_IG_USER_ID`, `META_ACCESS_TOKEN`)**  
   Meta for Developers → สร้าง App → ใช้ Long-lived Page Access Token ที่มีสิทธิ์ `pages_manage_posts`, `pages_read_engagement`, `instagram_basic`, `instagram_content_publish` *(IG ต้องเชื่อมกับ Facebook Page)*
3. **TikTok (`TIKTOK_ACCESS_TOKEN`)**  
   TikTok for Developers → เปิด **Content Posting API** (scope: `video.upload` สำหรับ Draft/Inbox หรือ `video.publish` สำหรับโพสต์ตรง)

---

## 3. คำสั่งใช้งาน
```powershell
# เช็กสเปกคลิป + Payload + Key (ยังไม่โพสต์จริง)
python e:\Anti-short\engine\upload_all.py e:\Anti-short\upload_pack\ep01.json --dry-run

# อัปครบ 4 แพลตฟอร์ม (ตั้ง mode: "draft" / "public" / "schedule" ในไฟล์ JSON)
python e:\Anti-short\engine\upload_all.py e:\Anti-short\upload_pack\ep01.json --platforms yt,fb,ig,tt

# หรือเลือกเฉพาะบางแอป
python e:\Anti-short\engine\upload_all.py e:\Anti-short\upload_pack\ep02.json --platforms yt,fb
```

> หมายเหตุ: หากตั้ง `"mode": "schedule"` ให้ใส่ `"schedule_at": "2026-12-26T18:00:00+07:00"` (รองรับโดย YouTube & Facebook; IG Graph API โพสต์ตอนรันหรือสร้าง container รอเผยแพร่; TikTok โหมด draft จะส่งเข้า Inbox ให้กดตรวจก่อนโพสต์)
