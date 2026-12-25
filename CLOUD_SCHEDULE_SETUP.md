# Cloud Auto-Publish — ตั้งเวลาโพสต์แบบปิดคอมได้ ฟรี 100%

ใช้ **GitHub Actions (Cron ทุก 30 นาที)** + **GitHub Releases (ฝากไฟล์ `.mp4` ฟรี)** — **ไม่ต้องผูกบัตรเครดิต ไม่เสียรายเดือน ปิดคอมได้ 100%**

---

## ตั้งค่าครั้งเดียว (5 ขั้น ~5 นาที)

1. **สร้าง Repo บน GitHub** (เช่น `plink-auto`) แล้ว push โฟลเดอร์ `e:\Anti-short` ขึ้นไป  
   *(มี [.gitignore](file:///e:/Anti-short/.gitignore) กันไม่ให้ `.env`, `secrets/`, และ `renders/` หลุดขึ้น GitHub แล้ว)*
2. **ใส่ Secrets 8 ตัว** ใน GitHub Repo: **`Settings → Secrets and variables → Actions → New repository secret`**  
   ก๊อปค่าจากเครื่องคุณไปวาง:
   - `YT_CLIENT_SECRETS_JSON` = เนื้อหาทั้งไฟล์ `e:\Anti-short\secrets\yt_client_secrets.json`
   - `YT_TOKEN_JSON` = เนื้อหาทั้งไฟล์ `e:\Anti-short\secrets\yt_token.json`
   - `META_PAGE_ID` = ค่าจาก `.env`
   - `META_IG_USER_ID` = ค่าจาก `.env`
   - `META_ACCESS_TOKEN` = ค่าจาก `.env` *(แนะนำแลกเป็น Long-lived / Never-expiring Page Token)*
   - `TIKTOK_CLIENT_KEY` = ค่าจาก `.env`
   - `TIKTOK_CLIENT_SECRET` = ค่าจาก `.env`
   - `TIKTOK_ACCESS_TOKEN` + `TIKTOK_REFRESH_TOKEN` = ค่าจาก `.env` *(สคริปต์ Auto-refresh ให้ทุกครั้งที่รัน)*
3. **ฝากไฟล์ `.mp4` ฟรี**: ใน Repo กด **Releases → Create a new release** (ตั้ง tag เช่น `videos`) → ลากไฟล์ `epXX_*.mp4` อัปใส่ → กด Publish → คลิกขวาที่ไฟล์เพื่อก๊อปลิงก์ `https://github.com/<USER>/<REPO>/releases/download/videos/epXX.mp4`
   *(ข้อดี: Instagram `video_url` API ดึงลิงก์นี้ไปโพสต์ตรงๆ ได้ แก้ปัญหา `ProcessingFailedError` จบถาวร!)*
4. **ตั้งคิวโพสต์** ใน [schedule_queue.json](file:///e:/Anti-short/schedule_queue.json) แล้ว `git push`:
   ```json
   {
     "items": [
       {
         "id": "ep02",
         "manifest": "upload_pack/ep02.json",
         "video_url": "https://github.com/USER/REPO/releases/download/videos/ep02_territory_war.mp4",
         "platforms": ["fb", "ig", "tt"],
         "mode": "public",
         "schedule_at": "2026-12-26T18:00:00+07:00",
         "status": "pending"
       }
     ]
   }
   ```
5. **ปิดคอมได้เลย!** GitHub Actions ([auto_publish.yml](file:///e:/Anti-short/.github/workflows/auto_publish.yml)) จะตื่นมาเช็กคิวทุก 30 นาที พองถึงเวลา `schedule_at` ก็ยิงโพสต์ **YT / FB / IG / TT** แล้วอัปเดตสถานะเป็น `"done"` ให้เองอัตโนมัติ

> หมายเหตุ TikTok Sandbox: ส่งเข้า **Inbox (Draft)** ให้กดยืนยัน 1 จิ้มบนมือถือจนกว่าแอปจะผ่าน Audit สำหรับโพสต์ Public ตรง
