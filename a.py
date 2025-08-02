import cv2
import numpy as np
from opencv.fr import FR
from opencv.fr.persons.schemas import PersonBase
from opencv.fr.search.schemas import SearchRequest

img1_path = r"C:\Users\HOME\Pictures\nikki1.jpg"
img2_path = r"C:\Users\HOME\Pictures\nikki.jpg"

# Load images for local comparison
img1 = cv2.imread(img1_path, cv2.IMREAD_GRAYSCALE)
img2 = cv2.imread(img2_path, cv2.IMREAD_GRAYSCALE)

if img1 is None or img2 is None:
    print("Error: One or both images could not be loaded.")
else:
    # API usage
    sdk = FR(
        backend_url="https://us.opencv.fr",
        developer_key="eA8VZBkMGQ3MGZjMTktN2U2Yi00MzhjLWFhY2ItNDZkZWQ3MTZjOGEw"
    )
    person = PersonBase(images=[img1_path], name="Nikitha")
    person = sdk.persons.create(person)
    search_request = SearchRequest([img2_path])
    result = sdk.search.search(search_request)
    print("API result:", result)

    # Local OpenCV feature comparison
    if img1.shape != img2.shape:
        print("mismatched (shape)")
    else:
        orb = cv2.ORB_create()
        kp1, des1 = orb.detectAndCompute(img1, None)
        kp2, des2 = orb.detectAndCompute(img2, None)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        if des1 is not None and des2 is not None:
            matches = bf.match(des1, des2)
            matches = sorted(matches, key=lambda x: x.distance)
            good_matches = [m for m in matches if m.distance < 50]
            if len(good_matches) > 10:
                print("matched (features)")
            else:
                print("mismatched (features)")
        else:
            print("mismatched (no descriptors)")