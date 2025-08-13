package main

import (
	"encoding/csv"
	"fmt"
	"log"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/dotabuff/manta"
)

func maisn() {
	// Create CSV file with timestamp
	timestamp := time.Now().Format("2006-01-02_15-04-05")
	csvFile, err := os.Create("positional_data_" + timestamp + ".csv")
	if err != nil {
		log.Fatalf("unable to create CSV file: %s", err)
	}
	defer csvFile.Close()

	// Create CSV writer
	csvWriter := csv.NewWriter(csvFile)
	defer csvWriter.Flush()

	// Write CSV headers
	headers := []string{
		"GameTime",
		"EntityType",
		"EntityClass",
		"PosX",
		"PosY",
		"PosZ",
		"Health",
		"MaxHealth",
		"Mana",
		"MaxMana",
		"Level",
		"Operation",
	}
	csvWriter.Write(headers)

	// Create a new parser instance from a file
	f, err := os.Open("my_replay.dem")
	if err != nil {
		log.Fatalf("unable to open file: %s", err)
	}
	defer f.Close()

	p, err := manta.NewStreamParser(f)
	if err != nil {
		log.Fatalf("unable to create parser: %s", err)
	}

	log.Printf("📁 Writing positional data to: positional_data_%s.csv\n", timestamp)
	log.Printf("🔍 Debug mode: Will show available fields for first few entities\n")

	// Helper function to write CSV row
	writeCSVRow := func(gameTime float32, entityType, entityClass string, posX, posY, posZ interface{}, health, maxHealth, mana, maxMana, level interface{}, operation string) {
		row := []string{
			fmt.Sprintf("%.2f", gameTime),
			entityType,
			entityClass,
			interfaceToString(posX),
			interfaceToString(posY),
			interfaceToString(posZ),
			interfaceToString(health),
			interfaceToString(maxHealth),
			interfaceToString(mana),
			interfaceToString(maxMana),
			interfaceToString(level),
			operation,
		}
		csvWriter.Write(row)
	}

	// Track game time
	var gameTime float32 = 0
	debugCount := 0

	// Entity updates for positional tracking
	entityCount := 0
	p.OnEntity(func(e *manta.Entity, op manta.EntityOp) error {
		entityCount++
		gameTime = float32(entityCount) * 0.1

		className := e.GetClassName()

		// Debug mode: Print all fields for first few interesting entities
		if debugCount < 10 && (strings.Contains(className, "CDOTA_Unit_Hero") ||
			strings.Contains(className, "CDOTA_BaseNPC") ||
			strings.Contains(className, "Tower") ||
			strings.Contains(className, "Creep")) {

			log.Printf("\n🔍 DEBUG Entity #%d: %s [%s]", debugCount+1, className, op.String())

			// Try some common field name patterns to see what's available
			commonFields := []string{
				"m_vecOrigin",
				"m_vecOrigin.x", "m_vecOrigin.y", "m_vecOrigin.z",
				"m_vecOrigin[0]", "m_vecOrigin[1]", "m_vecOrigin[2]",
				"m_iHealth", "m_iMaxHealth",
				"m_flMana", "m_flMaxMana",
				"m_iCurrentLevel",
				"CBodyComponent.m_cellX", "CBodyComponent.m_cellY",
				"m_cellX", "m_cellY",
				"m_vPos", "m_vPosition",
				"DT_BaseEntity.m_vecOrigin",
				"CTransform.m_vecOrigin",
			}

			log.Printf("Testing common field names:")
			foundFields := 0
			for _, field := range commonFields {
				if val := e.Get(field); val != nil {
					log.Printf("  %s: %v", field, val)
					foundFields++
				}
			}
			if foundFields == 0 {
				log.Printf("  No common fields found - entity may not have position data yet")
			}

			debugCount++
		}

		// Try multiple field name variations for positions
		var posX, posY, posZ interface{}

		// Try to find position data
		if posX == nil {
			for _, field := range []string{"m_vecOrigin[0]", "m_vecOrigin.x", "DT_BaseEntity.m_vecOrigin[0]", "CBodyComponent.m_cellX", "m_cellX"} {
				if val := e.Get(field); val != nil {
					posX = val
					break
				}
			}
		}
		if posY == nil {
			for _, field := range []string{"m_vecOrigin[1]", "m_vecOrigin.y", "DT_BaseEntity.m_vecOrigin[1]", "CBodyComponent.m_cellY", "m_cellY"} {
				if val := e.Get(field); val != nil {
					posY = val
					break
				}
			}
		}
		if posZ == nil {
			for _, field := range []string{"m_vecOrigin[2]", "m_vecOrigin.z", "DT_BaseEntity.m_vecOrigin[2]", "CBodyComponent.m_cellZ", "m_cellZ"} {
				if val := e.Get(field); val != nil {
					posZ = val
					break
				}
			}
		}

		// Try various health field names
		var health, maxHealth interface{}
		for _, field := range []string{"m_iHealth", "DT_BaseEntity.m_iHealth", "health"} {
			if val := e.Get(field); val != nil {
				health = val
				break
			}
		}
		for _, field := range []string{"m_iMaxHealth", "DT_BaseEntity.m_iMaxHealth", "maxHealth"} {
			if val := e.Get(field); val != nil {
				maxHealth = val
				break
			}
		}

		// Try various mana field names
		var mana, maxMana interface{}
		for _, field := range []string{"m_flMana", "DT_BaseEntity.m_flMana", "mana"} {
			if val := e.Get(field); val != nil {
				mana = val
				break
			}
		}
		for _, field := range []string{"m_flMaxMana", "DT_BaseEntity.m_flMaxMana", "maxMana"} {
			if val := e.Get(field); val != nil {
				maxMana = val
				break
			}
		}

		// Try various level field names
		var level interface{}
		for _, field := range []string{"m_iCurrentLevel", "DT_BaseEntity.m_iCurrentLevel", "level"} {
			if val := e.Get(field); val != nil {
				level = val
				break
			}
		}

		// Track hero positions and stats
		if strings.Contains(className, "CDOTA_Unit_Hero") {
			if posX != nil || posY != nil || health != nil {
				writeCSVRow(gameTime, "HERO", className, posX, posY, posZ, health, maxHealth, mana, maxMana, level, op.String())
			}
		}

		// Track creep and neutral positions
		if strings.Contains(className, "CDOTA_BaseNPC_Creep") {
			if posX != nil || posY != nil {
				writeCSVRow(gameTime, "CREEP", className, posX, posY, posZ, health, maxHealth, nil, nil, nil, op.String())
			}
		}

		if strings.Contains(className, "CDOTA_BaseNPC_Neutral") {
			if posX != nil || posY != nil {
				writeCSVRow(gameTime, "NEUTRAL", className, posX, posY, posZ, health, maxHealth, nil, nil, nil, op.String())
			}
		}

		// Track building positions and status
		if strings.Contains(className, "CDOTA_BaseNPC_Building") {
			if posX != nil || posY != nil {
				writeCSVRow(gameTime, "BUILDING", className, posX, posY, posZ, health, maxHealth, nil, nil, nil, op.String())
			}
		}

		// Track tower positions specifically
		if strings.Contains(className, "CDOTA_BaseNPC_Tower") {
			if posX != nil || posY != nil {
				writeCSVRow(gameTime, "TOWER", className, posX, posY, posZ, health, maxHealth, nil, nil, nil, op.String())
			}
		}

		// Track ward positions
		if strings.Contains(className, "CDOTA_NPC_Observer_Ward") {
			if posX != nil || posY != nil {
				writeCSVRow(gameTime, "OBSERVER_WARD", className, posX, posY, posZ, nil, nil, nil, nil, nil, op.String())
			}
		}

		if strings.Contains(className, "CDOTA_NPC_Sentry_Ward") {
			if posX != nil || posY != nil {
				writeCSVRow(gameTime, "SENTRY_WARD", className, posX, posY, posZ, nil, nil, nil, nil, nil, op.String())
			}
		}

		return nil
	})

	// Start parsing the replay
	p.Start()

	log.Printf("✅ CSV export complete! Data saved to: positional_data_%s.csv\n", timestamp)
	log.Printf("📊 Total entities processed: %d\n", entityCount)
}

// Helper function to convert interface{} to string for CSV
func interfaceToString(val interface{}) string {
	if val == nil {
		return ""
	}

	switch v := val.(type) {
	case float64:
		return fmt.Sprintf("%.2f", v)
	case float32:
		return fmt.Sprintf("%.2f", v)
	case int:
		return strconv.Itoa(v)
	case int32:
		return strconv.Itoa(int(v))
	case int64:
		return strconv.FormatInt(v, 10)
	case uint32:
		return strconv.FormatUint(uint64(v), 10)
	case uint64:
		return strconv.FormatUint(v, 10)
	case string:
		return v
	default:
		return fmt.Sprintf("%v", v)
	}
}
