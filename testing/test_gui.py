import customtkinter as ctk 

root = ctk.CTk()

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")


root.geometry("500x400")
root.title("Live Speech Translator")

for i in range(100):
    root.grid_rowconfigure(i, weight=1)
root.grid_columnconfigure(0, weight=4)  # Label (80%)
root.grid_columnconfigure(1, weight=1)  # Button (20%)

label_livelog = ctk.CTkLabel(master=root, text="starting...", anchor="w", )
label_livelog.grid(row=0, column=0, rowspan=10, sticky="nsew", padx=(10,5), pady=10)

button_settings = ctk.CTkButton(master=root, text="Settings")
button_settings.grid(row=0, column=1, rowspan=10, sticky="nsew", padx=(5,10), pady=10)

textbox_STT = ctk.CTkTextbox(master=root)
textbox_STT.grid(row=10, column=0, columnspan=2, rowspan=45, sticky="nsew", padx=10, pady=(0,5))

textbox_TTS = ctk.CTkTextbox(master=root)
textbox_TTS.grid(row=55, column=0, columnspan=2, rowspan=45, sticky="nsew", padx=10, pady=(5,10))

root.mainloop()